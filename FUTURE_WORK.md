# Future work — reminders

## 1. Leave-one-site-out (LOSO) + sequence-level split — NOT RUN YET

**Why:** the paper's biggest acknowledged gap (Sect. 2.3 gap (ii), 4.9, 4.12 "Generalisation was not
tested", and Conclusion future work). The current frame-level split puts every site in both train and
val, and about 50% of val frames have a near-duplicate in train. The 0.73 mAP@0.50:0.95 is therefore a
*within-sequence* estimate. LOSO measures performance at a site the model has never seen. The SeaClear
authors saw YOLOv6-S drop from 68.3% to about 20% mAP under this shift.

**Script (written; only the dataset build was attempted, and it hit a memory error):**
`scripts/13_leave_one_site_out.py`

- Builds 6 leak-checked datasets under `data/yolo_splits/`: `loso_<Site>` for each of Bistrina,
  Jakljan, Lokrum, Slano and Marseille (train on 4 sites, val on the held-out one), plus `sequence`
  (whole contiguous-frame runs go to either train or val).
- Each fold trains from COCO `yolov8m.pt` with Stage-1 settings. It must never start from
  `runs/stage1|stage2` weights, because those saw every site and would leak.
- Results go to `reports/generalisation_splits.csv/.md`, with the delta vs the frame-level split.

**Planned run: 30 epochs per fold** (about 4–5 h each on the RTX 4060 with workers=0, so about
1–1.5 days for all 6).

```powershell
.\venv\Scripts\python.exe scripts\13_leave_one_site_out.py --build-only
```
```powershell
.\venv\Scripts\python.exe scripts\13_leave_one_site_out.py --epochs 30 --site Marseille --site Bistrina
```
```powershell
.\venv\Scripts\python.exe scripts\13_leave_one_site_out.py --epochs 30 --sequence
```
```powershell
.\venv\Scripts\python.exe scripts\13_leave_one_site_out.py --epochs 30
```
(The last command runs every fold.)

**Before running:**
- Close memory-heavy apps first. The script needs several GB of free commit memory. The first
  `--build-only` attempt hit `MemoryError` while Stage 1 was training.
- Run one GPU job at a time.
- Start with the two biggest sites (Marseille, Bistrina) if time is short.
- Note: 30 epochs is shorter than the 120-epoch main run. Report LOSO deltas against a 30-epoch
  frame-level control, or state the mismatch.

## 2. Other follow-ups from the reproduction

- **Two-stage gain didn't reproduce** (our S2 − S1 = −0.010 mAP@0.50:0.95 vs paper +0.036). Test the
  hypothesis that the paper's Stage 1 was undertrained: retrain Stage 1 with checkpoint selection and
  early stopping on the *contaminated* 2,222 val set and see if it stops around epoch 46.
- **Explicit material-pure mapping:** run `02_consolidate_and_convert.py --explicit-mapping` (mapping
  is in `config.yaml`) and retrain to remove the label-purity flaw.
- **Latency:** profile why batch-1 inference is about 20 ms on the RTX 4060 (FP16 barely helps). Try
  the High-performance power plan, `torch.backends.cudnn.benchmark`, or a TensorRT export.
- **workers=2:** increase the Windows page file to restore the paper's dataloader setting.
