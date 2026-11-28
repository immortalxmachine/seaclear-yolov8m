# Reproduction summary - ours vs paper

All model metrics are **validation estimates** (val used for checkpoint selection; no held-out test set; frame-level split -> within-sequence estimates).

## Table 1 - label space

| group | source_cats | instances | share_% | mismatched | mismatched_% | paper_cats | paper_instances |
|---|---|---|---|---|---|---|---|
| plastic | 15 | 8458 | 26.8000 | 4501 | 53.2000 | 15 | 8458 |
| metal | 4 | 1604 | 5.1000 | 0 | 0.0000 | 4 | 1604 |
| foam | 1 | 1110 | 3.5000 | 1110 | 100.0000 | 1 | 1110 |
| other | 20 | 20383 | 64.6000 | 5115 | 25.1000 | 20 | 20383 |

## Split by site

| site | train | val | paper_train | paper_val | diff_val |
|---|---|---|---|---|---|
| Bistrina | 2928 | 724 | 2917 | 735 | -11 |
| Marseille | 2765 | 676 | 2764 | 677 | -1 |
| Lokrum | 773 | 199 | 772 | 200 | -1 |
| Jakljan | 231 | 75 | 241 | 65 | 10 |
| Slano | 191 | 48 | 194 | 45 | 3 |

## Near-duplicates

_not produced yet_

## Table 3 - leakage effect

| metric | contaminated (2,222) | clean (1,722) | delta | paper contaminated | paper clean | paper delta |
|---|---|---|---|---|---|---|
| P | 0.9345 | 0.9225 | -0.0120 | 0.9386 | 0.9301 | -0.0085 |
| R | 0.9190 | 0.9022 | -0.0167 | 0.9033 | 0.8839 | -0.0194 |
| mAP50 | 0.9606 | 0.9503 | -0.0104 | 0.9502 | 0.9379 | -0.0123 |
| mAP50_95 | 0.7505 | 0.7277 | -0.0228 | 0.7336 | 0.7067 | -0.0269 |

## Table 4 - Stage 1 vs Stage 2

| metric | stage1 | stage2 | gain | paper stage1 | paper stage2 | paper gain |
|---|---|---|---|---|---|---|
| P | 0.9432 | 0.9225 | -0.0206 | 0.8890 | 0.9301 | 0.0411 |
| R | 0.9088 | 0.9022 | -0.0065 | 0.8657 | 0.8839 | 0.0182 |
| mAP50 | 0.9541 | 0.9503 | -0.0038 | 0.9221 | 0.9379 | 0.0158 |
| mAP50_95 | 0.7372 | 0.7277 | -0.0095 | 0.6705 | 0.7067 | 0.0362 |

## Table 5 - per group (Stage 2)

| group | P | R | AP50 | AP50_95 | F1 |
|---|---|---|---|---|---|
| plastic | 0.9220 | 0.9007 | 0.9454 | 0.7309 | 0.9112 |
| metal | 0.9281 | 0.8985 | 0.9519 | 0.7092 | 0.9131 |
| foam | 0.9208 | 0.9170 | 0.9618 | 0.7563 | 0.9189 |
| other | 0.9192 | 0.8927 | 0.9419 | 0.7144 | 0.9058 |
| mean | 0.9225 | 0.9022 | 0.9503 | 0.7277 | 0.9122 |

## Latency

| metric | ours FP32 | ours FP16 | paper |
|---|---|---|---|
| pre-process (ms) | 3.1300 | 3.1400 | 0.24 |
| inference (ms) | 20.3300 | 19.9000 | 14.9 |
| NMS / post (ms) | 3.1000 | 3.0800 | 1.13 |
| total (ms) | 26.5600 | 26.1300 | 16.27 |
| FPS | 37.6000 | 38.3000 | 61.5 |
| params | 25842076.0000 | 25842076.0000 | 25842076 |
| GFLOPs | 78.7000 | 78.7000 | 78.7 |
| checkpoint (MB) | 52.0000 | 52.0000 | ~50 |

- stage1: optimizer MuSGD lr0=0.01 momentum=0.9, training 18.59 h, best epoch 117, epochs run 120
- stage2: optimizer AdamW lr0=0.00125 momentum=0.9, training 4.47 h, best epoch 30, epochs run 30

## Deviations

1. **Hardware**: RTX 4060 Laptop (8 GB) instead of RTX 3050 Laptop (4 GB). `batch=8`, `imgsz=640`
   kept for fidelity; wall-clock times and latency are not directly comparable.
2. **Kaggle auth**: `~/.kaggle/access_token` (Kaggle CLI 2.x) rather than `kaggle.json`. Added `six`
   to requirements (Kaggle 2.2.5 imports it without declaring it).
3. **Image ids**: COCO `file_name`s are globally unique, so images are mapped to their site-camera
   folder by filename; output ids are `<site>__<camera>__<stem>`.
4. **Split per site**: totals match (6,888 / 1,722) but per-site counts differ slightly from the
   paper's re-drawn split (Bistrina val 724 vs 735, Jakljan 75 vs 65, Slano 48 vs 45, Lokrum 199 vs
   200, Marseille 676 vs 677) because the paper's pre-shuffle ordering is unknown. Here ids are sorted
   before the seed-42 shuffle.
5. **Near-duplicates by site**: Jakljan 16.0% of val within <= 10 bits vs paper "< 10%", attributable
   to the different split draw (only 75 val frames). Every other number is within ~1 point except
   Lokrum (46.2% vs 53.0%).
6. **workers=0** for training (prompt-sanctioned Windows fallback). With `workers=2`, each dataloader
   worker re-imports torch's CUDA DLLs (~0.5 GB of committed memory each), and the run failed with
   WinError 1455 ("paging file is too small") because other apps on the machine held most of the
   27 GB commit limit. This slows data loading but doesn't change the model or results.
7. **label_smoothing=0.05** (Stage 2) is passed for fidelity but has no effect in Ultralytics 8.x.
9. **Stage 1 trained much longer than in the paper.** Early stopping never triggered: the best
   epoch was 117 of 120 (paper: best 26, stopped at 46). Stage 1 reached mAP@0.50:0.95 = 0.737,
   above the paper's final Stage 2 (0.707). **Stage 2 then *lowered* every metric** (−0.0095
   mAP@0.50:0.95). The paper's +0.036 two-stage gain does not reproduce. The likely explanation is
   that the paper's Stage 1 was undertrained, since it was checkpoint-selected and early-stopped on
   a val directory containing 500 training images. That explanation is a hypothesis; it hasn't
   been tested.
10. **Latency is slower than the paper despite a faster GPU:** 26.6 ms FP32 / 26.1 ms FP16 (about
   38 FPS) against 16.27 ms. FP16 barely helps, so per-call overhead (Python dispatch,
   1920x1080 JPEG decode, Windows/laptop GPU clocks on the Balanced plan) dominates over GPU
   compute. Params (25,842,076) and GFLOPs (78.7) match exactly.
8. **Table 3** contaminated set is a simulation (val + 500 seeded train images), not the exact 500
   images duplicated by the original bug.

