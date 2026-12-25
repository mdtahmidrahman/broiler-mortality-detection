/* BroilerVision Studio Frontend */

const state = {
  models: { detectors: [], classifiers: [] },
  videoFile: null,
  imageFile: null,
  mode: "side_by_side",
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ---------------------------------------------------------------------------
// Segmented tracking mode selector
// ---------------------------------------------------------------------------
document.querySelectorAll("#modeGroup .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#modeGroup .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
  });
});

// Range slider readouts
[
  ["vidConf", "vidConfVal"],
  ["vidIou", "vidIouVal"],
  ["imgConf", "imgConfVal"],
  ["imgIou", "imgIouVal"],
].forEach(([inputId, valId]) => {
  $(inputId).addEventListener("input", () => {
    $(valId).textContent = Number($(inputId).value).toFixed(2);
  });
});

// ---------------------------------------------------------------------------
// Drag & Drop helpers
// ---------------------------------------------------------------------------
function bindDropzone(zoneId, inputId, infoId, runBtnId, onFile) {
  const zone = $(zoneId);
  const input = $(inputId);
  const info = $(infoId);
  const runBtn = $(runBtnId);

  zone.addEventListener("click", () => input.click());
  ["dragenter", "dragover"].forEach((ev) =>
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
    })
  );
  zone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files?.[0];
    if (file) handle(file);
  });
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    if (file) handle(file);
  });

  function handle(file) {
    onFile(file);
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    info.textContent = `${file.name} (${mb} MB)`;
    runBtn.disabled = false;
  }
}

bindDropzone("videoDropzone", "videoInput", "videoFileInfo", "runVideoBtn", (f) => {
  state.videoFile = f;
});
bindDropzone("imageDropzone", "imageInput", "imageFileInfo", "runImageBtn", (f) => {
  state.imageFile = f;
});

// ---------------------------------------------------------------------------
// Model Discovery
// ---------------------------------------------------------------------------
async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.models = data;

    const badge = $("deviceBadge");
    if (data.device && data.device.startsWith("cuda")) {
      badge.textContent = `GPU Active (${data.device.toUpperCase()})`;
      badge.className = "badge badge-gpu";
    } else {
      badge.textContent = `CPU Mode (${(data.device || "cpu").toUpperCase()})`;
      badge.className = "badge badge-cpu";
    }

    const hintEl = $("modelHint");
    if (data.hint) {
      hintEl.textContent = data.hint;
      hintEl.classList.remove("hidden");
    } else {
      hintEl.classList.add("hidden");
    }

    const total = data.detectors.length + data.classifiers.length;
    $("modelCountPill").textContent = String(total);

    populateSelect("vidDetector", data.detectors, false);
    populateSelect("imgDetector", data.detectors, false);
    populateSelect("vidClassifier", data.classifiers, true, "None (Detect & Track Only)");

    renderModelCards("detectorsList", data.detectors, "No YOLO .pt files found.");
    renderModelCards("classifiersList", data.classifiers, "No temporal classifier .pt files found.");
  } catch (err) {
    console.error(err);
    $("deviceBadge").textContent = "Server unreachable";
    $("deviceBadge").className = "badge badge-neutral";
  }
}

function populateSelect(id, items, allowNone, noneLabel = "None") {
  const sel = $(id);
  sel.innerHTML = "";
  items.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.id} (${m.size_mb} MB)`;
    sel.appendChild(opt);
  });
  if (allowNone) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = noneLabel;
    sel.appendChild(opt);
  }
  if (items.length === 0 && !allowNone) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No .pt detector found";
    sel.appendChild(opt);
  }
}

function renderModelCards(containerId, items, emptyText) {
  const el = $(containerId);
  if (!items.length) {
    el.innerHTML = `<p class="muted-p">${emptyText}</p>`;
    return;
  }
  el.innerHTML = items
    .map(
      (m) => `
      <div class="model-item">
        <div>
          <div class="m-name">${m.id}</div>
          <div class="m-sub">${m.location} &bull; ${m.size_mb} MB</div>
        </div>
        <span class="badge badge-gpu">${m.kind}</span>
      </div>`
    )
    .join("");
}

$("refreshModelsBtn").addEventListener("click", loadModels);

$("uploadModelBtn").addEventListener("click", async () => {
  const file = $("modelUploadInput").files?.[0];
  const msg = $("modelUploadMsg");
  if (!file) {
    msg.textContent = "Select a .pt file first.";
    return;
  }
  msg.textContent = "Uploading...";
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/models/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    msg.textContent = `Uploaded ${data.uploaded}`;
    await loadModels();
  } catch (err) {
    msg.textContent = err.message;
  }
});

// ---------------------------------------------------------------------------
// Image Detection
// ---------------------------------------------------------------------------
$("runImageBtn").addEventListener("click", async () => {
  if (!state.imageFile) return;
  const detId = $("imgDetector").value;
  if (!detId) return;

  $("runImageBtn").disabled = true;
  $("runImageBtn").textContent = "Running YOLO...";
  $("imageError").classList.add("hidden");
  $("imageEmpty").classList.add("hidden");

  const fd = new FormData();
  fd.append("file", state.imageFile);
  fd.append("detector_id", detId);
  fd.append("conf", $("imgConf").value);
  fd.append("iou", $("imgIou").value);
  fd.append("imgsz", $("imgSize").value);

  try {
    const res = await fetch("/api/detect/image", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Image detection failed");

    $("imagePreview").src = `${data.output_url}?t=${Date.now()}`;
    $("downloadImageBtn").href = data.download_url;
    $("downloadImageBtn").classList.remove("hidden");

    $("imageMetaBar").innerHTML = `
      <span>Objects: <strong>${data.total_detections}</strong></span>
      <span>Size: <strong>${data.width}&times;${data.height}</strong></span>
      <span>Time: <strong>${data.inference_ms} ms</strong></span>
      <span>Classes: <strong>${(data.detector_classes || []).join(", ") || "N/A"}</strong></span>
    `;

    const chips = Object.entries(data.class_counts || {})
      .map(([k, v]) => {
        const isDead = k.toLowerCase().includes("dead") || k.toLowerCase().includes("mortal");
        return `<span class="chip ${isDead ? "chip-alert" : ""}">${k}: <strong>${v}</strong></span>`;
      })
      .join("");
    $("imageClassChips").innerHTML = chips || `<span class="muted">No objects detected at current confidence.</span>`;

    if (data.detections?.length) {
      $("imageDetTableWrap").innerHTML = `
        <table>
          <thead><tr><th>#</th><th>Class</th><th>Conf</th><th>BBox (x1, y1, x2, y2)</th></tr></thead>
          <tbody>
            ${data.detections
              .map(
                (d) => `<tr>
                  <td>${d.id}</td>
                  <td>${d.class_name}</td>
                  <td>${d.confidence.toFixed(3)}</td>
                  <td>[${d.bbox_xyxy.join(", ")}]</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    } else {
      $("imageDetTableWrap").innerHTML = "";
    }

    $("imageResultWrap").classList.remove("hidden");
  } catch (err) {
    $("imageError").textContent = err.message;
    $("imageError").classList.remove("hidden");
  } finally {
    $("runImageBtn").disabled = false;
    $("runImageBtn").textContent = "🔍 Detect Objects in Image";
  }
});

// ---------------------------------------------------------------------------
// Video Pipeline (Async job + polling)
// ---------------------------------------------------------------------------
$("runVideoBtn").addEventListener("click", async () => {
  if (!state.videoFile) return;
  const detId = $("vidDetector").value;
  if (!detId) return;

  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  $("runVideoBtn").disabled = true;
  $("runVideoBtn").textContent = "Processing...";
  $("videoError").classList.add("hidden");
  $("videoEmpty").classList.add("hidden");
  $("videoResultWrap").classList.add("hidden");
  $("videoDownloads").classList.add("hidden");
  $("videoProgressBox").classList.remove("hidden");
  setProgress(0.02, "Uploading video...");

  const fd = new FormData();
  fd.append("file", state.videoFile);
  fd.append("detector_id", detId);
  fd.append("classifier_id", $("vidClassifier").value);
  fd.append("mode", state.mode);
  fd.append("conf", $("vidConf").value);
  fd.append("iou", $("vidIou").value);
  fd.append("imgsz", $("vidImgsz").value);
  fd.append("frame_step", $("vidFrameStep").value);
  fd.append("max_frames", $("vidMaxFrames").value);
  fd.append("stat_alert_windows", $("vidAlertWin").value);

  try {
    const res = await fetch("/api/detect/video", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to start video job");

    const jobId = data.job_id;
    state.pollTimer = setInterval(() => pollJob(jobId), 800);
    pollJob(jobId);
  } catch (err) {
    showVideoError(err.message);
  }
});

function setProgress(frac, msg) {
  const pct = Math.round(Math.max(0, Math.min(1, frac)) * 100);
  $("videoProgressFill").style.width = `${pct}%`;
  $("videoProgressPct").textContent = `${pct}%`;
  $("videoProgressMsg").textContent = msg;
}

function showVideoError(msg) {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
  $("videoProgressBox").classList.add("hidden");
  $("videoError").textContent = msg;
  $("videoError").classList.remove("hidden");
  $("runVideoBtn").disabled = false;
  $("runVideoBtn").textContent = "▶ Run Video Detection & Tracking";
}

async function pollJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Polling failed");

    setProgress(job.progress || 0, job.message || job.status);

    if (job.status === "completed") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      renderVideoResult(job.result);
      $("videoProgressBox").classList.add("hidden");
      $("runVideoBtn").disabled = false;
      $("runVideoBtn").textContent = "▶ Run Video Detection & Tracking";
    } else if (job.status === "failed") {
      showVideoError(job.error || "Video processing failed.");
    }
  } catch (err) {
    showVideoError(err.message);
  }
}

function renderVideoResult(r) {
  $("videoPlayer").src = `${r.output_url}?t=${Date.now()}`;
  $("downloadVideoBtn").href = r.download_url;
  $("downloadReportBtn").href = r.report_url;
  $("videoDownloads").classList.remove("hidden");

  $("videoMetaBar").innerHTML = `
    <span>Mode: <strong>${r.mode.replaceAll("_", " ")}</strong></span>
    <span>Frames: <strong>${r.frames_processed}</strong>${r.total_video_frames ? ` / ${r.total_video_frames}` : ""}</span>
    <span>Output: <strong>${r.output_resolution} @ ${r.fps}fps</strong></span>
    <span>Step: <strong>${r.frame_step}</strong> (T=${r.seq_len})</span>
    <span>Elapsed: <strong>${r.elapsed_sec}s</strong></span>
    <span>Codec: <strong>${r.h264_transcoded ? "H.264" : "mp4v"}</strong></span>
  `;

  const panels = [];
  if (r.bytetrack) panels.push(metricPanelHTML(r.bytetrack, "bytetrack"));
  if (r.fixed) panels.push(metricPanelHTML(r.fixed, "fixed"));
  $("videoMetricsGrid").innerHTML = panels.join("");

  const tables = [];
  if (r.bytetrack?.top_tracks?.length) tables.push(trackTableHTML("ByteTrack — Top Stationary IDs", r.bytetrack.top_tracks));
  if (r.fixed?.top_tracks?.length) tables.push(trackTableHTML("Fixed-Box — Top Stationary IDs", r.fixed.top_tracks));
  $("videoTablesWrap").innerHTML = tables.join("");

  $("videoResultWrap").classList.remove("hidden");
}

function metricPanelHTML(m, kind) {
  return `
    <div class="metric-panel ${kind}">
      <h3>${m.mode}</h3>
      <div class="kpi-row">
        <div class="kpi"><div class="val">${m.total_tracks}</div><div class="lbl">Total IDs</div></div>
        <div class="kpi"><div class="val" style="color:var(--green)">${m.final_moving}</div><div class="lbl">Moving</div></div>
        <div class="kpi"><div class="val" style="color:var(--coral)">${m.final_stationary}</div><div class="lbl">Stationary</div></div>
        <div class="kpi"><div class="val" style="color:var(--red)">${m.alert_track_count}</div><div class="lbl">Alerts</div></div>
        <div class="kpi"><div class="val">${m.evaluated_tracks}</div><div class="lbl">Eval'd (8f)</div></div>
        <div class="kpi"><div class="val">${m.mean_iou_vs_init_box ?? "–"}</div><div class="lbl">Mean IoU</div></div>
      </div>
    </div>`;
}

function trackTableHTML(title, rows) {
  return `
    <div class="table-scroll">
      <table>
        <thead><tr><th colspan="5">${title}</th></tr>
        <tr><th>ID</th><th>State</th><th>Conf</th><th>Max Stat</th><th>Alert</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (t) => `<tr>
                <td>#${t.track_id}</td>
                <td>${t.last_state}</td>
                <td>${t.confidence.toFixed(2)}</td>
                <td>${t.max_stationary_windows}w</td>
                <td>${t.alert ? '<span style="color:var(--red);font-weight:700">ALERT</span>' : "OK"}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

// Boot
loadModels();
