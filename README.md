# Early Detection of Dead Broilers Using Temporal Persistence, Multi-Branch Motion Fusion, and Cross-View Attention

Course project and research report for **SWE 458: Neural Network and Deep Learning Lab**, Department of Software Engineering, 5th Batch.

This repository replicates and extends the temporal-persistence mortality framework of **Park & Song (2026)** (*Poultry Science*, 105, 107236) and the multi-view tracking setup of **Soster et al. (2026)** (*Poultry Science*, 105, 106759) using five public datasets across seven reproducible Jupyter notebooks (`NB 01`-`07`), plus an interactive upload-and-classify demo (`webapp/`).

![Pipeline Overview](docs/figures/fig1_soft_pipeline.png)

## Team Members

| Student Name | Student ID | Program & Batch |
|---|---|---|
| Sadman Islam | `232-134-013` | Software Engineering, 5th Batch |
| MD Shaheenur Rashid | `232-134-020` | Software Engineering, 5th Batch |
| Md. Tahmid Rahman | `232-134-039` | Software Engineering, 5th Batch |

## Key Links

- **Final Paper:** [`docs/Thesis_Report_Dead_Broiler_Detection.pdf`](docs/Thesis_Report_Dead_Broiler_Detection.pdf)
- **Google Drive (Datasets, `.npz` Shards, & `.pt` Checkpoints):** [Open Shared Drive Folder](https://drive.google.com/drive/folders/1Wl-0k4KXnXRcpYsUHbUp3o2e4uOYig9G?usp=sharing)

> Heavy `.zip` datasets, `.npz` preprocessed arrays, `.pt` model checkpoints, and raw `.mp4` demo uploads are stored on Google Drive (excluded via `.gitignore` to keep the repository lightweight).

## Repository Structure

```text
broiler-mortality-detection/
├── docs/
│   ├── Thesis_Report_Dead_Broiler_Detection.pdf       # Final A4 thesis report 
│   └── figures/                                       # Architecture & summary diagrams
├── notebooks/                                         # Executed Colab notebooks with outputs & plots (NB 01–07)                         
├── outputs/
│   ├── metrics/                                       # Verified CSV summaries & per-epoch training histories
│   ├── figures/                                       # Saved plots from Colab runs (heatmaps, curves, ROC)
│   └── splits/splits.json                             # Leak-free (sample, track_id) group split
└── webapp/                                            # Upload-image/video tracking & behavior classifier demo
    ├── broilervision_colab_kaggle_gpu_demo.ipynb      # Interactive Colab/Kaggle GPU demo notebook
    ├── app.py, inference.py, static/, run.ps1         # Local web app
    ├── outputs/                                       # Pre-rendered example outputs (image + tracked videos)
    └── uploads/img_43143174ca.jpg                     # Ready sample image
```

## Datasets

| Dataset | Size | Contents | Used In |
|---|---:|---|---|
| [MVBroTrack_v2.zip](https://github.com/decide-ugent/multi-view-broiler-tracking) | 1.51 GB | 24 multi-view `.mp4` clips, 927 GT tracks (samples 1–3), 227 det. images, `yolo8x/11x_1920.pt`, calibrations | `NB 01`; `E0`–`E5`; `E6` live |
| [Poultry Mortality Detection v19](https://universe.roboflow.com/suguna-foods-private-limited-fjgdl/poultry-mortality-detection-zpykq/dataset/19) | 551.4 MB | 6,330 images (`5,475 train / 429 valid / 426 test`), class `Dead-Bird-Annotations` | `E0` dead FT; `E6` dead AE |
| [Dead chicken detector v1](https://universe.roboflow.com/ameer-ali-chandio-l3df5/dead-chicken-detector/dataset/1) | 2.4 MB | 38 images (35 used for OOD eval), class `dead_bird` | `E0` OOD test |
| [Chicken Health Images (RGB & Thermal)](https://www.kaggle.com/datasets/ekosupriyanto/chicken-health-images-dataset-rgb-thermal) | 89.2 MB | 600 paired RGB + IR thermal images (200 healthy, 200 sick, 200 dead) | `E5b`; `E6b` |
| [ChickenAct (ChickenVerse)](https://doi.org/10.5281/zenodo.20672799) | 1.88 GB | 15,250 single-bird `.mp4` clips, 15 behaviors, farms `F01`–`F05` | `E8` cross-farm test |

## Summary of Results (`E0`–`E8`)

All PyTorch experiments trained on Google Colab (NVIDIA T4 GPU) using four callbacks (`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateauCallback`, `CSVLogger`) and leak-free `(sample, track_id)` group splits (`train = 3,449`, `val = 670`, `test = 772` eight-frame clips).

![Consolidated Summary](docs/figures/fig10_soft_summary.png)

### Object Detection & Tracking (`E0`, `NB 02`)

| Model | Dataset | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| `YOLOv8x_1920` (included) | MVBroTrack SVD (46 imgs) | 0.953 | 0.919 | 0.964 | 0.732 |
| `YOLO11x_1920` (included) | MVBroTrack SVD (46 imgs) | **0.954** | **0.944** | **0.977** | **0.774** |
| `YOLO26l` (fine-tuned, 15 ep) | MVBroTrack SVD (46 imgs) | 0.902 | 0.818 | 0.900 | 0.603 |
| `YOLO26l` (fine-tuned, 10 ep) | Mortality v19 test (426 imgs) | 0.768 | **0.905** | **0.875** | 0.565 |
| `YOLO26l` (fine-tuned, 10 ep) | DeadChickenSmall OOD (35 imgs) | 0.711 | 0.641 | 0.677 | 0.376 |

*Tracking drift (frames 15–105, 73 matched IDs):* Fixed bbox dropped `−0.094` (`0.941 → 0.847`) vs. `YOLO26l + ByteTrack` dropping `−0.023` (`0.790 → 0.767`).

### Temporal Classification, Multi-Branch Fusion, & Attention (`E1`–`E5b`)

| Exp | Model | Trainable (M) | Test Macro-F1 | Balanced Acc. | Notes |
|---|---|---:|---:|---:|---|
| `E1` | ResNet-18 + BiLSTM (frozen) | 0.66 | 0.7438 | 0.7340 | Baseline feature extraction |
| `E2a` | ResNet-18 + BiLSTM (partial FT, L3–L4) | 11.15 | 0.9335 | 0.9260 | Best single-stream FT mode |
| `E2b` | ResNet-18 + BiLSTM (full FT) | 11.83 | 0.9068 | 0.9045 | Mild early-layer overfitting |
| `E3` | Concat DWConv + BiLSTM (`use_kin=False`) | 11.08 | **0.9553** | **0.9638** | 30.7K DWConv frame-diff branch |
| `E4` | Concat DWConv + MHA Transformer (`use_kin=False`) | 11.75 | 0.9381 | 0.9525 | 2-layer, 4-head self-attention |
| `E5` (abl.) | Single-view cam 9 (no cross-attn.) | — | 0.8169 → **0.2278** | — | `−72.1%` drop at 50% occlusion |
| `E5` (prop.) | Multi-view cross-attention (`cam 9 ↔ cam 10`) | — | **0.8345 → 0.7827** | — | `−6.2%` drop (`+0.5549` recovery) |
| `E5b` | Bidirectional RGB ↔ Thermal cross-attn. | — | 1.0000* | 1.0000* | *Distinct per-class backgrounds |

### Autoencoder, Synthetic Threshold Sweep, & Cross-Farm Transfer (`E6`–`E8`)

- **`E6` / `E6b` (96.5K DWConv Autoencoder, pixel MSE):** Inverted ROC-AUC (`0.3034` cross-domain; `0.3358` same-archive dead vs. healthy) because sawdust litter, wire mesh, and feeder bars raised normal crop MSE above smooth gray concrete dead-bird floors.
- **`E7` (Synthetic Persistence + Fusion):** Cutoffs `72.1 / 89.6 / 91.0`; `θ = 95` achieved `F1 = 1.0000` with `503.5 min (~8.4 h)` mean simulated lead time; fused `τ = 0.71` gave `F1 = 1.0000` (synthetic gap between `91` and `120`).
- **`E8` (ChickenAct 4-group cross-farm):** `0.9894` validation Macro-F1 (`F01`–`F04`) → `0.7255` on unseen farm `F05` (`523` clips, `−0.2639` drop).

## How to Run the Notebooks

1. Add the [shared Google Drive folder](https://drive.google.com/drive/folders/1Wl-0k4KXnXRcpYsUHbUp3o2e4uOYig9G?usp=sharing) shortcut to your Drive as `broiler_project` (inside `MyDrive/`).
2. Open any notebook in `notebooks/` in Google Colab with a **T4 GPU** runtime and run `01` → `07` sequentially (every notebook mounts Google Drive and creates outputs under `broiler_project/outputs/`).
3. To review outputs without re-training, inspect the executed notebooks in `notebooks_with_results/` or the CSVs/figures in `outputs/`.

## Interactive Upload & Tracking Demo (`webapp/`)

Upload any broiler **image** or **video** to detect birds, track IDs, and classify **Stationary vs. Moving**:

- **Colab / Kaggle GPU notebook:** open [`webapp/broilervision_colab_kaggle_gpu_demo.ipynb`](webapp/broilervision_colab_kaggle_gpu_demo.ipynb) and upload an image or video when prompted.
- **Local web app (Windows):** place `yolo11x_1920.pt` and `E2a_resnet18_partial_bilstm_best.pt` (from Google Drive `outputs/checkpoints/`) into `webapp/models/`, then run `webapp/run.ps1`.
- **Pre-rendered sample outputs (ready to view in `webapp/outputs/`):**
  - `img_43143174ca_det.jpg` — single-image detection example
  - `vid_c483fb01c91d_bytetrack.mp4` — ByteTrack tracking + Stationary/Moving labels
  - `vid_1c8f2320c5b6_fixed.mp4` — fixed-box baseline comparison
  - `vid_16ffd58b3367_side_by_side.mp4` & `vid_550153844c2b_side_by_side.mp4` — side-by-side comparison videos

## Primary References

1. Park, E., & Song, J. (2026). Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior. *Poultry Science*, 105, 107236. https://doi.org/10.1016/j.psj.2026.107236
2. Soster, P., Cardoen, T., et al. (2026). Behavioral patterns in broiler chickens monitored with a multi-view tracking system. *Poultry Science*, 105, 106759. https://doi.org/10.1016/j.psj.2026.106759
3. Supriyanto, E., Isnanto, R. R., & Purnomo, S. H. (2024). Developing chicken health classification model using a CNN-SVM approach. *Ingénierie des Systèmes d'Information*, 29(6), 2525–2532. https://doi.org/10.18280/isi.290637
4. Amirivojdan, A., et al. (2027). ChickenVerse: An open large-scale multi-task dataset for chicken detection, segmentation, and behavior recognition. *Computers and Electronics in Agriculture*, 259, 112771. https://doi.org/10.1016/j.compag.2026.112771
