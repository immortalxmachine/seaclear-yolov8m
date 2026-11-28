# Leakage-Controlled Two-Stage YOLOv8m for Multi-Site Underwater Debris Detection

[![Paper](https://img.shields.io/badge/Paper-ICECAA%202026%20(accepted)-b31b1b)](https://drive.google.com/file/d/1au8-MliSrQa7LJpggS-K3vKixpDEJ2Yd/view?usp=sharing)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hugging%20Face-ffcc4d)](https://huggingface.co/immortalxmachine/seaclear-yolov8m)
![Python](https://img.shields.io/badge/Python-3.11-3776ab)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.18-0b23a9)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Code, audits, trained models and a web app for the paper
**"Leakage-Controlled Evaluation of a Two-Stage YOLOv8m Pipeline for Multi-Site Underwater Debris Detection"**,
by Vijayalakshmi K, Karukamalesh R, Nitesh Viyas P and Adhithyaa V P (SRM Institute of Science and Technology).
The paper was accepted at the *4th International Conference on Edge Computing and Applications (ICECAA 2026)*,
Gnanamani College of Technology, Namakkal, India, 4–5 December 2026 (paper ID ICECAA-60).

- 📄 **Paper:** [PDF (Google Drive)](https://drive.google.com/file/d/1au8-MliSrQa7LJpggS-K3vKixpDEJ2Yd/view?usp=sharing)
- 🤗 **Trained weights:** [huggingface.co/immortalxmachine/seaclear-yolov8m](https://huggingface.co/immortalxmachine/seaclear-yolov8m)
- 📊 **Every reproduced table and figure:** [`reports/SUMMARY.md`](reports/SUMMARY.md)

![Pipeline overview](reports/figures/fig1_pipeline_overview.png)

## What's in here

The full pipeline is rebuilt from scratch on the SeaClear Marine Debris Dataset (8,610 ROV frames,
31,555 boxes, 5 Adriatic/Mediterranean sites). It covers:

- COCO → YOLO conversion and the paper's 40 → 4 keyword label consolidation.
- A **leak-free** seeded 80/20 split. The original prep script leaked 500 images into val; this one
  wipes its output folders on every run and checks filename and MD5 overlap before every train/eval step.
- **Three audits:** train/val leakage, pHash near-duplicates, and label purity.
- **Two-stage transfer learning:** Stage 1 is MuSGD, Stage 2 is AdamW at 8× lower lr.
- Evaluation, a latency benchmark, and a deliberately contaminated re-run that measures the leak's effect.
- A **Flask web app** with an interactive viewer, dashboard, history, a ground-truth comparison page and a JSON API.

| Validation estimates (1,722 frames) | Ours S1 | Ours S2 | Paper S1 | Paper S2 |
|---|---|---|---|---|
| Precision | 0.943 | 0.923 | 0.889 | 0.930 |
| Recall | 0.909 | 0.902 | 0.866 | 0.884 |
| mAP@0.50 | 0.954 | 0.950 | 0.922 | 0.938 |
| mAP@0.50:0.95 | **0.737** | 0.728 | 0.671 | 0.707 |

Table 1, the label-purity audit, the near-duplicate audit and the leakage effect all reproduce.
The two-stage gain does not: once Stage 1 trains to convergence, Stage 2 slightly lowers every metric.
See [`reports/deviations.md`](reports/deviations.md).

## Quick start: run the web app with the trained model

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe scripts\download_weights.py --stage 2
.\venv\Scripts\python.exe webapp\app.py          # http://127.0.0.1:5000
```

## Repository layout

```
config.yaml          paths, seed, keyword table, hyper-parameters, paper reference values
scripts/             00_download_kaggle → 13_leave_one_site_out, run_all.py, download_weights.py
reports/             every table (.csv + .md), figures/ (300 dpi), SUMMARY.md, deviations.md
runs/stage*/         args.yaml + results.csv for each training stage (weights on Hugging Face)
webapp/              Flask app: core.py (inference, DB), app.py (routes + API), templates/, static/
FUTURE_WORK.md       leave-one-site-out plan and other follow-ups
```

## Setup (full reproduction)

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"   # must be True
```

Kaggle credentials: create an API token at <https://www.kaggle.com/settings> and save it as
`%USERPROFILE%\.kaggle\kaggle.json` (legacy) or `%USERPROFILE%\.kaggle\access_token` (new CLI).

## Run

The whole pipeline:

```powershell
.\venv\Scripts\python.exe scripts\run_all.py                 # 00 -> 12 + SUMMARY.md
.\venv\Scripts\python.exe scripts\run_all.py --skip-train    # evaluate existing weights only
.\venv\Scripts\python.exe scripts\run_all.py --from 05       # resume from a phase
```

Or one phase at a time (run from the project root):

| Phase | Script | Output |
|---|---|---|
| 0 | `00_download_kaggle.py` | `data/raw/` (never edited) |
| 1 | `01_inspect_dataset.py` | `reports/categories.csv`, `site_camera_counts.csv`, `image_index.csv` |
| 2 | `02_consolidate_and_convert.py [--explicit-mapping]` | `data/staging/`, `reports/category_groups.csv` |
| 3 | `03_split.py` | `data/yolo/`, `reports/split_manifest.csv`, `split_site_counts.csv` |
| 4a | `04_audit_leakage.py` | `reports/leakage_audit.md` |
| 4b | `05_audit_near_duplicates.py` | `reports/near_duplicates.*`, figures |
| 4c | `06_audit_label_purity.py` | `reports/table1_label_space.md`, `label_purity.md` |
| 5 | `07_train_stage1.py [--resume]` | `runs/stage1/`, `reports/stage1_optimizer.txt` |
| 6 | `08_train_stage2.py [--resume] [--force-paper-optimizer]` | `runs/stage2/`, `reports/table2_training_config.md` |
| 7 | `09_evaluate.py` | Tables 4–5, Fig 3–4 |
| 8 | `10_reproduce_leakage_effect.py` | Table 3 |
| 9 | `11_benchmark_latency.py` | `reports/latency.*` |
| 10 | `12_make_figures.py` | `reports/figures/*.png` (300 dpi) |
| – | `make_summary.py` | `reports/SUMMARY.md` |

### Web app

Start it with `.\venv\Scripts\python.exe webapp\app.py`, then open <http://127.0.0.1:5000>. The model loads
once at startup, on the GPU if one is available.

| Page | What it does |
|---|---|
| **Detect** | Upload by drag-and-drop, browse or Ctrl+V paste, with a file list showing thumbnails and sizes. Images or videos (frames sampled evenly). Sliders for confidence and NMS IoU, per-group toggles, presets (Screening / Balanced / High precision). |
| **Batch results** | Batch statistics, per-group bars, and a toggle between the annotated and original view for each frame. |
| **Detail** | Interactive SVG box overlay with hover tooltips, a live confidence filter, group toggles, and box / filled / hidden styles. Sortable and filterable detection table, confidence histogram, notes, download (annotated or original JPG, CSV, JSON), prev/next (← →), full screen (F), delete. |
| **Dashboard** | Totals, detections by group, share bar, activity per day, confidence and object-size distributions (stacked by group), data-table view, recent uploads. |
| **History** | Search, filter by group or source, pagination, thumbnails, CSV export, delete or clear all. |
| **Validation samples** | Runs the model on a random val frame (optionally by site) beside the ground truth, with TP/FP/FN per group at IoU ≥ 0.5. |
| **Model** | Model card with Tables 1–5, leakage and near-duplicate charts, training configs, latency, caveats and every report figure. |
| **API** | `GET /api/health`, `POST /api/predict`, `GET /api/uploads[/<id>]`, `GET /api/stats`, with try-it buttons. |

Storage: SQLite (`webapp/detections.db`: tables `batches`, `uploads`, `detections`) and images under
`webapp/storage/`. Group colours come from a categorical palette that passes colour-blind checks.
Group names are always printed alongside the colour.

### Expected runtimes

The paper reports about 9 h of training in total on an RTX 3050 Laptop (4 GB): Stage 1 took 5.49 h and
stopped early at epoch 46. This rebuild (RTX 4060 Laptop, `workers=0`) took **18.6 h for Stage 1**
(no early stop; best epoch 117) and **4.5 h for Stage 2**. Evaluation, Table 3, latency and figures add
about 30 min. `batch=8` is kept for fidelity regardless of VRAM. On Windows, use `workers=0` if
dataloader workers fail with WinError 1455: each worker loads torch's CUDA DLLs and needs about 0.5 GB
of committed memory.

## Headline reproduction results

| | Ours S1 | Ours S2 | Paper S1 | Paper S2 |
|---|---|---|---|---|
| mAP@0.50 | 0.954 | 0.950 | 0.922 | 0.938 |
| mAP@0.50:0.95 | 0.737 | 0.728 | 0.671 | 0.707 |

These reproduce: Table 1, the label-purity audit, the near-duplicate audit and the leakage effect
(Table 3: −0.023 vs −0.027). This does **not** reproduce: the two-stage gain. Once Stage 1 is trained
to convergence, Stage 2 lowers every metric slightly. See `reports/SUMMARY.md` and
`reports/deviations.md`.

## The leakage fix

The original prep script created output folders with `os.makedirs(..., exist_ok=True)` and never
cleared them. Repeated runs with different shuffles therefore left 500 images in both `train/` and
`val/`, and val held 2,222 files instead of 1,722. This inflated mAP@0.50:0.95 by about 0.027
(Table 3). Now:

- `03_split.py` runs `shutil.rmtree` on `data/yolo/images` and `labels` before every write.
- `common.assert_no_leakage()` checks filename and MD5 overlap. It runs before every training and
  evaluation step and aborts if any overlap is found.
- `10_reproduce_leakage_effect.py` rebuilds a contaminated val set on purpose to show the effect.

## Threats to validity

- **Frame-level split.** Consecutive video frames fall on both sides of the split. 50% of val frames
  are within 8 pHash bits of a train frame, and Marseille is near-duplicated almost entirely. The
  metrics are therefore *within-sequence* estimates, not cross-site generalisation.
- **No held-out test set.** Val was also used for checkpoint selection, so all numbers are validation
  estimates.
- **Coarse, impure labels.** The keyword table puts glass, fibre, ceramic and paper into `plastic`,
  living sponge into `foam`, and litter into `other`. Group names are identifiers, not materials.
- **Single run, single seed (42)**, and the augmentations were not ablated.
- `optimizer="auto"` overrides the configured `lr0`/`momentum`. The values actually applied are logged
  in `reports/stage*_optimizer.txt`.
