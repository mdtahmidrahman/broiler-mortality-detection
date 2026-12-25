"""
Inference engine for Broiler Detection & Temporal Activity Classification.

Supports:
1. Single-image YOLO detection (yolo11x_1920.pt or any dropped-in mortality/broiler YOLO .pt)
2. Video pipeline with 3 tracking modes:
   - "bytetrack"    : Ultralytics ByteTrack active tracking + 8-frame ResNet18-BiLSTM classification
   - "fixed"        : Park & Song fixed first-frame box baseline + 8-frame ResNet18-BiLSTM classification
   - "side_by_side" : Synchronized ByteTrack (left) vs Fixed-Box (right) visual comparison
3. Auto-discovery of .pt weights in both the project root and webapp/models/
4. H.264 transcoding via ffmpeg for smooth in-browser HTML5 video playback
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

# ---------------------------------------------------------------------------
# Paths & constants (exact match to NB01 / NB03 training preprocessing)
# ---------------------------------------------------------------------------
WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent
MODELS_DIR = WEBAPP_DIR / "models"
UPLOADS_DIR = WEBAPP_DIR / "uploads"
OUTPUTS_DIR = WEBAPP_DIR / "outputs"

for _d in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 8
CROP_SIZE = 128
PAD_RATIO = 0.20

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

CLASS_NAMES = {0: "Stationary", 1: "Moving"}

# BGR colors for OpenCV drawing (teal / coral / amber / alert red)
COLOR_MOVING = (152, 193, 42)       # bright teal-green
COLOR_STATIONARY = (71, 99, 255)    # coral red
COLOR_ALERT = (35, 35, 255)         # intense red
COLOR_BUFFER = (64, 191, 245)       # amber gold
COLOR_DET_DEFAULT = (212, 182, 6)   # cyan-teal
COLOR_DEAD = (48, 48, 255)          # red for mortality detectors

_CLASSIFIER_HINTS = ("resnet", "bilstm", "lstm", "dwconv", "convnext", "e1_", "e2", "e3", "e4", "e5", "ae_")


# ---------------------------------------------------------------------------
# Model architecture (exact match to NB03 ResNetBiLSTM)
# ---------------------------------------------------------------------------
class ResNetBiLSTM(nn.Module):
    def __init__(self, hidden: int = 128, num_layers: int = 1, dropout: float = 0.3, num_classes: int = 2):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 3, H, W)
        B, T, C, H, W = x.shape
        feats = self.backbone(x.view(B * T, C, H, W)).view(B, T, 512)
        out, _ = self.lstm(feats)
        return self.head(out.mean(dim=1))


# ---------------------------------------------------------------------------
# Model discovery & caching
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _classify_pt_file(path: Path) -> str:
    name = path.name.lower()
    if any(h in name for h in _CLASSIFIER_HINTS):
        return "classifier"
    return "detector"


def discover_models() -> Dict[str, List[Dict]]:
    """Scan PROJECT_ROOT and webapp/models/ for .pt model files."""
    seen = set()
    detectors: List[Dict] = []
    classifiers: List[Dict] = []

    search_dirs = [MODELS_DIR, PROJECT_ROOT]
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.pt")):
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            size_mb = round(p.stat().st_size / (1024 * 1024), 1)
            rel_loc = "webapp/models" if d == MODELS_DIR else "project root"
            kind = _classify_pt_file(p)
            info = {
                "id": p.name,
                "name": p.stem,
                "path": str(resolved),
                "size_mb": size_mb,
                "location": rel_loc,
                "kind": kind,
            }
            if kind == "classifier":
                classifiers.append(info)
            else:
                detectors.append(info)

    return {"detectors": detectors, "classifiers": classifiers}


class ModelCache:
    """Thread-safe lazy cache for loaded YOLO detectors & temporal classifiers."""

    def __init__(self) -> None:
        self.device = get_device()
        self._lock = threading.Lock()
        self._detectors: Dict[str, object] = {}
        self._classifiers: Dict[str, Tuple[ResNetBiLSTM, Dict]] = {}

    def get_detector(self, model_path: str):
        from ultralytics import YOLO

        with self._lock:
            if model_path not in self._detectors:
                self._detectors[model_path] = YOLO(model_path)
            return self._detectors[model_path]

    def get_classifier(self, model_path: str) -> Tuple[ResNetBiLSTM, Dict]:
        with self._lock:
            if model_path not in self._classifiers:
                ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
                state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

                # Infer LSTM hidden size, layers, and num_classes from state dict
                hidden = 128
                num_classes = 2
                num_layers = 1
                if "lstm.weight_hh_l0" in state:
                    hidden = int(state["lstm.weight_hh_l0"].shape[1])
                layer_ids = [
                    int(k.split("_l")[1].split("_")[0])
                    for k in state.keys()
                    if k.startswith("lstm.weight_ih_l") and "reverse" not in k
                ]
                if layer_ids:
                    num_layers = max(layer_ids) + 1
                if "head.2.weight" in state:
                    num_classes = int(state["head.2.weight"].shape[0])

                model = ResNetBiLSTM(hidden=hidden, num_layers=num_layers, num_classes=num_classes)
                model.load_state_dict(state, strict=True)
                model.to(self.device).eval()

                meta = {
                    "hidden": hidden,
                    "num_layers": num_layers,
                    "num_classes": num_classes,
                    "best_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
                    "monitor": ckpt.get("monitor") if isinstance(ckpt, dict) else None,
                    "best_value": float(ckpt["best_value"]) if isinstance(ckpt, dict) and ckpt.get("best_value") is not None else None,
                }
                self._classifiers[model_path] = (model, meta)
            return self._classifiers[model_path]


MODEL_CACHE = ModelCache()


# ---------------------------------------------------------------------------
# Geometry & preprocessing helpers (identical to NB01)
# ---------------------------------------------------------------------------
def crop_patch(frame_rgb: np.ndarray, box_xyxy: Tuple[float, float, float, float],
               pad_ratio: float = PAD_RATIO, out_size: int = CROP_SIZE) -> Optional[np.ndarray]:
    H, W = frame_rgb.shape[:2]
    x1b, y1b, x2b, y2b = box_xyxy
    w, h = x2b - x1b, y2b - y1b
    if w <= 1 or h <= 1:
        return None
    px, py = w * pad_ratio, h * pad_ratio
    x1 = int(max(0, math.floor(x1b - px)))
    y1 = int(max(0, math.floor(y1b - py)))
    x2 = int(min(W, math.ceil(x2b + px)))
    y2 = int(min(H, math.ceil(y2b + py)))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return cv2.resize(frame_rgb[y1:y2, x1:x2], (out_size, out_size), interpolation=cv2.INTER_AREA)


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def classify_sequences_batch(
    model: ResNetBiLSTM,
    device: torch.device,
    seq_crops_list: List[List[np.ndarray]],
) -> List[Tuple[int, float]]:
    """Run batch inference on a list of 8-frame RGB crop lists. Returns [(pred_cls, conf), ...]."""
    if not seq_crops_list:
        return []
    batch_arr = np.stack([np.stack(crops, axis=0) for crops in seq_crops_list], axis=0)  # (B, T, H, W, 3)
    batch_arr = batch_arr.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0          # (B, T, 3, H, W)
    # Apply ImageNet normalization across B and T
    batch_arr = (batch_arr - IMAGENET_MEAN.reshape(1, 1, 3, 1, 1)) / IMAGENET_STD.reshape(1, 1, 3, 1, 1)
    tensor = torch.from_numpy(batch_arr).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()
    out: List[Tuple[int, float]] = []
    for p in probs:
        cls_id = int(np.argmax(p))
        out.append((cls_id, float(p[cls_id])))
    return out


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _draw_label_box(
    img: np.ndarray,
    box_xyxy: Tuple[float, float, float, float],
    label: str,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.65, W / 2200.0))
    txt_thick = 1 if scale < 0.55 else 2
    (tw, th), baseline = cv2.getTextSize(label, font, scale, txt_thick)
    ly1 = max(0, y1 - th - baseline - 6)
    ly2 = ly1 + th + baseline + 6
    lx2 = min(W - 1, x1 + tw + 8)
    cv2.rectangle(img, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(img, label, (x1 + 4, ly2 - baseline - 3), font, scale, (15, 20, 28), txt_thick, cv2.LINE_AA)


def _draw_hud_banner(img: np.ndarray, title: str, stats_text: str, accent: Tuple[int, int, int]) -> None:
    H, W = img.shape[:2]
    bar_h = max(36, int(H * 0.055))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, bar_h), (12, 20, 34), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
    cv2.line(img, (0, bar_h), (W, bar_h), accent, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    s_title = max(0.5, min(0.85, W / 1800.0))
    s_stats = max(0.4, min(0.68, W / 2200.0))
    cv2.putText(img, title, (12, int(bar_h * 0.68)), font, s_title, accent, 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(stats_text, font, s_stats, 1)
    cv2.putText(img, stats_text, (max(12, W - tw - 14), int(bar_h * 0.68)), font, s_stats, (230, 240, 248), 1, cv2.LINE_AA)


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for candidate in (Path(r"C:\ffmpeg\ffmpeg.exe"), Path(r"C:\ffmpeg\bin\ffmpeg.exe")):
        if candidate.exists():
            return str(candidate)
    return None


def transcode_to_h264(src_path: Path, dst_path: Path) -> Path:
    """Convert OpenCV mp4v output into browser-compatible H.264 MP4 when ffmpeg is available."""
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return src_path
    cmd = [
        ffmpeg, "-y",
        "-i", str(src_path),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0:
        try:
            src_path.unlink(missing_ok=True)
        except OSError:
            pass
        return dst_path
    return src_path


# ---------------------------------------------------------------------------
# 1. Single-Image Detection
# ---------------------------------------------------------------------------
def run_image_detection(
    image_path: Path,
    detector_path: str,
    output_path: Path,
    conf: float = 0.30,
    iou: float = 0.45,
    imgsz: int = 1280,
) -> Dict:
    t0 = time.time()
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError("Could not read uploaded image file.")
    H, W = img_bgr.shape[:2]

    detector = MODEL_CACHE.get_detector(detector_path)
    results = detector.predict(source=img_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    r = results[0]
    names = r.names if hasattr(r, "names") else {}

    annotated = img_bgr.copy()
    detections = []
    class_counts: Dict[str, int] = defaultdict(int)

    if r.boxes is not None and len(r.boxes) > 0:
        xyxy_arr = r.boxes.xyxy.cpu().numpy()
        conf_arr = r.boxes.conf.cpu().numpy()
        cls_arr = r.boxes.cls.cpu().numpy().astype(int)

        for idx, (box, c, cid) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
            cname = str(names.get(cid, f"class_{cid}"))
            class_counts[cname] += 1
            is_dead = "dead" in cname.lower() or "mortal" in cname.lower()
            color = COLOR_DEAD if is_dead else COLOR_DET_DEFAULT
            label = f"{cname} {c:.2f}"
            _draw_label_box(annotated, tuple(box), label, color, thickness=max(2, int(W / 600)))
            detections.append({
                "id": idx + 1,
                "class_name": cname,
                "confidence": round(float(c), 4),
                "bbox_xyxy": [round(float(v), 1) for v in box],
            })

    _draw_hud_banner(
        annotated,
        f"YOLO DETECTION ({Path(detector_path).stem})",
        f"{len(detections)} objects | {W}x{H} | {(time.time() - t0)*1000:.0f} ms",
        COLOR_DET_DEFAULT,
    )
    cv2.imwrite(str(output_path), annotated)

    return {
        "width": W,
        "height": H,
        "total_detections": len(detections),
        "class_counts": dict(class_counts),
        "detections": detections[:200],
        "inference_ms": round((time.time() - t0) * 1000, 1),
        "detector_classes": [str(v) for v in names.values()] if isinstance(names, dict) else list(names),
        "output_filename": output_path.name,
    }


# ---------------------------------------------------------------------------
# 2. Video Pipeline: ByteTrack vs Fixed-Box vs Side-by-Side
# ---------------------------------------------------------------------------
class _TrackState:
    __slots__ = (
        "tid", "init_box", "last_box", "last_sampled_frame", "buf",
        "pred_cls", "pred_conf", "stat_streak", "max_stat_streak",
        "total_evals", "mov_evals", "stat_evals", "ious",
    )

    def __init__(self, tid: int, box: Tuple[float, float, float, float]):
        self.tid = tid
        self.init_box = box
        self.last_box = box
        self.last_sampled_frame = -10**9
        self.buf: deque = deque(maxlen=SEQ_LEN)
        self.pred_cls: Optional[int] = None
        self.pred_conf: float = 0.0
        self.stat_streak: int = 0
        self.max_stat_streak: int = 0
        self.total_evals: int = 0
        self.mov_evals: int = 0
        self.stat_evals: int = 0
        self.ious: List[float] = []


def _summarize_tracks(states: Dict[int, _TrackState], stat_alert_windows: int, mode_label: str) -> Dict:
    total_ids = len(states)
    evaluated_ids = sum(1 for s in states.values() if s.total_evals > 0)
    currently_moving = sum(1 for s in states.values() if s.pred_cls == 1)
    currently_stationary = sum(1 for s in states.values() if s.pred_cls == 0)
    alert_ids = sorted(
        [s.tid for s in states.values() if s.max_stat_streak >= stat_alert_windows]
    )
    all_ious = [v for s in states.values() for v in s.ious]
    mean_iou_vs_init = round(float(np.mean(all_ious)), 4) if all_ious else None

    top_stationary = sorted(
        [
            {
                "track_id": s.tid,
                "max_stationary_windows": s.max_stat_streak,
                "total_evals": s.total_evals,
                "last_state": CLASS_NAMES.get(s.pred_cls, "Buffering"),
                "confidence": round(s.pred_conf, 3),
                "alert": s.max_stat_streak >= stat_alert_windows,
            }
            for s in states.values()
        ],
        key=lambda x: (x["max_stationary_windows"], x["total_evals"]),
        reverse=True,
    )[:15]

    return {
        "mode": mode_label,
        "total_tracks": total_ids,
        "evaluated_tracks": evaluated_ids,
        "final_moving": currently_moving,
        "final_stationary": currently_stationary,
        "alert_track_count": len(alert_ids),
        "alert_track_ids": alert_ids[:50],
        "mean_iou_vs_init_box": mean_iou_vs_init,
        "top_tracks": top_stationary,
    }


def _update_and_draw_mode(
    canvas: np.ndarray,
    frame_rgb: np.ndarray,
    frame_idx: int,
    active_boxes: List[Tuple[int, Tuple[float, float, float, float]]],
    states: Dict[int, _TrackState],
    classifier: Optional[ResNetBiLSTM],
    device: torch.device,
    frame_step: int,
    stat_alert_windows: int,
    title: str,
    accent: Tuple[int, int, int],
) -> None:
    """Append sampled crops, run batched temporal classification, and draw overlays."""
    pending_tids: List[int] = []
    pending_seqs: List[List[np.ndarray]] = []

    for tid, box in active_boxes:
        if tid not in states:
            states[tid] = _TrackState(tid, box)
        st = states[tid]
        st.last_box = box
        st.ious.append(iou_xyxy(st.init_box, box))

        if frame_idx - st.last_sampled_frame >= frame_step:
            crop = crop_patch(frame_rgb, box)
            if crop is not None:
                st.buf.append(crop)
                st.last_sampled_frame = frame_idx
                if len(st.buf) == SEQ_LEN and classifier is not None:
                    pending_tids.append(tid)
                    pending_seqs.append(list(st.buf))

    if pending_seqs and classifier is not None:
        preds = classify_sequences_batch(classifier, device, pending_seqs)
        for tid, (cls_id, conf_val) in zip(pending_tids, preds):
            st = states[tid]
            st.pred_cls = cls_id
            st.pred_conf = conf_val
            st.total_evals += 1
            if cls_id == 0:
                st.stat_evals += 1
                st.stat_streak += 1
                st.max_stat_streak = max(st.max_stat_streak, st.stat_streak)
            else:
                st.mov_evals += 1
                st.stat_streak = 0

    n_mov, n_stat, n_buf, n_alert = 0, 0, 0, 0
    for tid, box in active_boxes:
        st = states[tid]
        if st.pred_cls is None:
            color = COLOR_BUFFER
            tag = f"#{tid} buf {len(st.buf)}/{SEQ_LEN}" if classifier is not None else f"#{tid} broiler"
            n_buf += 1
        elif st.pred_cls == 1:
            color = COLOR_MOVING
            tag = f"#{tid} MOV {st.pred_conf:.2f}"
            n_mov += 1
        else:
            is_alert = st.stat_streak >= stat_alert_windows
            if is_alert:
                color = COLOR_ALERT
                tag = f"#{tid} STAT! {st.stat_streak}w ({st.pred_conf:.2f})"
                n_alert += 1
            else:
                color = COLOR_STATIONARY
                tag = f"#{tid} STAT {st.stat_streak}w ({st.pred_conf:.2f})"
            n_stat += 1

        _draw_label_box(canvas, box, tag, color, thickness=3 if (st.pred_cls == 0 and st.stat_streak >= stat_alert_windows) else 2)

    if classifier is not None:
        stats_line = f"IDs:{len(active_boxes)}  Mov:{n_mov}  Stat:{n_stat}  Alert:{n_alert}  Buf:{n_buf}"
    else:
        stats_line = f"Detected IDs:{len(active_boxes)} (no classifier)"
    _draw_hud_banner(canvas, title, stats_line, accent)


def run_video_pipeline(
    video_path: Path,
    detector_path: str,
    classifier_path: Optional[str],
    output_path: Path,
    mode: str = "side_by_side",
    conf: float = 0.30,
    iou: float = 0.45,
    imgsz: int = 960,
    frame_step: int = 5,
    max_frames: int = 300,
    stat_alert_windows: int = 4,
    progress_cb: Optional[Callable[[float, str, int, int], None]] = None,
) -> Dict:
    """
    Process a video using Fixed-Box, ByteTrack, or Side-by-Side mode.
    Returns summary dict + browser-playable MP4 output path.
    """
    if mode not in ("bytetrack", "fixed", "side_by_side"):
        raise ValueError(f"Invalid mode: {mode}")

    t0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_frames = min(total_video_frames, max_frames) if (max_frames > 0 and total_video_frames > 0) else (max_frames if max_frames > 0 else total_video_frames)

    if progress_cb:
        progress_cb(0.02, "Loading models...", 0, cap_frames)

    # IMPORTANT: Load a fresh YOLO instance per tracking job when using ByteTrack so track IDs reset cleanly.
    from ultralytics import YOLO
    detector_bt = YOLO(detector_path) if mode in ("bytetrack", "side_by_side") else None
    detector_fix = MODEL_CACHE.get_detector(detector_path) if mode in ("fixed", "side_by_side") else None

    classifier: Optional[ResNetBiLSTM] = None
    clf_meta: Dict = {}
    if classifier_path:
        classifier, clf_meta = MODEL_CACHE.get_classifier(classifier_path)

    # Keep side-by-side resolution comfortable for browser playback & fast encoding
    if mode == "side_by_side":
        pane_w = min(W, 960)
        pane_h = int(round(H * (pane_w / max(W, 1))))
        out_w, out_h = pane_w * 2, pane_h
    else:
        scale = min(1.0, 1280.0 / max(W, 1))
        out_w = int(round(W * scale))
        out_h = int(round(H * scale))
        pane_w, pane_h = out_w, out_h

    # Ensure even dimensions for libx264 yuv420p
    out_w += out_w % 2
    out_h += out_h % 2

    tmp_mp4 = output_path.with_suffix(".raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_mp4), fourcc, float(fps), (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter.")

    bt_states: Dict[int, _TrackState] = {}
    fix_states: Dict[int, _TrackState] = {}
    fixed_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []

    frame_idx = 0
    try:
        while True:
            if max_frames > 0 and frame_idx >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Initialize Fixed-Box positions from frame 0 detections (Park & Song baseline)
            if frame_idx == 0 and mode in ("fixed", "side_by_side"):
                det_res = detector_fix.predict(source=frame_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
                if det_res.boxes is not None and len(det_res.boxes) > 0:
                    xyxy_arr = det_res.boxes.xyxy.cpu().numpy()
                    for i, b in enumerate(xyxy_arr, start=1):
                        fixed_boxes.append((i, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))

            # ByteTrack boxes for current frame
            bt_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
            if mode in ("bytetrack", "side_by_side"):
                tr_res = detector_bt.track(
                    source=frame_bgr,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                )[0]
                if tr_res.boxes is not None and len(tr_res.boxes) > 0:
                    xyxy_arr = tr_res.boxes.xyxy.cpu().numpy()
                    if tr_res.boxes.id is not None:
                        ids = tr_res.boxes.id.int().cpu().tolist()
                    else:
                        ids = list(range(1, len(xyxy_arr) + 1))
                    for tid, b in zip(ids, xyxy_arr):
                        bt_boxes.append((int(tid), (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))

            if mode == "bytetrack":
                canvas = frame_bgr.copy()
                _update_and_draw_mode(
                    canvas, frame_rgb, frame_idx, bt_boxes, bt_states,
                    classifier, MODEL_CACHE.device, frame_step, stat_alert_windows,
                    f"BYTETRACK  |  Frame {frame_idx}", COLOR_MOVING,
                )
                out_frame = cv2.resize(canvas, (out_w, out_h)) if (canvas.shape[1] != out_w or canvas.shape[0] != out_h) else canvas

            elif mode == "fixed":
                canvas = frame_bgr.copy()
                _update_and_draw_mode(
                    canvas, frame_rgb, frame_idx, fixed_boxes, fix_states,
                    classifier, MODEL_CACHE.device, frame_step, stat_alert_windows,
                    f"FIXED-BOX  |  Frame {frame_idx}", COLOR_BUFFER,
                )
                out_frame = cv2.resize(canvas, (out_w, out_h)) if (canvas.shape[1] != out_w or canvas.shape[0] != out_h) else canvas

            else:  # side_by_side
                left = frame_bgr.copy()
                right = frame_bgr.copy()
                _update_and_draw_mode(
                    left, frame_rgb, frame_idx, bt_boxes, bt_states,
                    classifier, MODEL_CACHE.device, frame_step, stat_alert_windows,
                    f"BYTETRACK  |  F{frame_idx}", COLOR_MOVING,
                )
                _update_and_draw_mode(
                    right, frame_rgb, frame_idx, fixed_boxes, fix_states,
                    classifier, MODEL_CACHE.device, frame_step, stat_alert_windows,
                    f"FIXED-BOX  |  F{frame_idx}", COLOR_BUFFER,
                )
                left_r = cv2.resize(left, (out_w // 2, out_h))
                right_r = cv2.resize(right, (out_w - out_w // 2, out_h))
                out_frame = np.hstack([left_r, right_r])
                cv2.line(out_frame, (out_w // 2, 0), (out_w // 2, out_h), (255, 255, 255), 2)

            writer.write(out_frame)
            frame_idx += 1

            if progress_cb and (frame_idx % 3 == 0 or frame_idx == cap_frames):
                denom = max(cap_frames, frame_idx, 1)
                frac = 0.05 + 0.85 * min(1.0, frame_idx / denom)
                progress_cb(frac, f"Processing frame {frame_idx}/{denom}...", frame_idx, denom)
    finally:
        cap.release()
        writer.release()

    if progress_cb:
        progress_cb(0.93, "Encoding browser-playable H.264 MP4...", frame_idx, max(cap_frames, frame_idx))

    final_path = transcode_to_h264(tmp_mp4, output_path)
    elapsed = round(time.time() - t0, 2)

    summary = {
        "mode": mode,
        "frames_processed": frame_idx,
        "total_video_frames": total_video_frames,
        "fps": round(float(fps), 2),
        "input_resolution": f"{W}x{H}",
        "output_resolution": f"{out_w}x{out_h}",
        "frame_step": frame_step,
        "seq_len": SEQ_LEN,
        "elapsed_sec": elapsed,
        "device": str(MODEL_CACHE.device),
        "classifier_meta": clf_meta,
        "output_filename": final_path.name,
        "h264_transcoded": final_path == output_path,
        "bytetrack": _summarize_tracks(bt_states, stat_alert_windows, "ByteTrack") if mode in ("bytetrack", "side_by_side") else None,
        "fixed": _summarize_tracks(fix_states, stat_alert_windows, "Fixed-Box") if mode in ("fixed", "side_by_side") else None,
    }
    if progress_cb:
        progress_cb(1.0, "Completed!", frame_idx, frame_idx)
    return summary
