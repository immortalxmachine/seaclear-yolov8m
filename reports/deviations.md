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
