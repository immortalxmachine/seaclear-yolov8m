"""Phase 6: Stage-2 refinement from runs/stage1/weights/best.pt."""
import argparse
import json
import sys
import time

import torch

from common import CFG, assert_no_leakage, p, set_seed, write_report
from train_utils import acquire_lock, capture_logs, parse_optimizer, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force-paper-optimizer", action="store_true",
                    help="set optimizer=AdamW, lr0=1.25e-3 explicitly instead of 'auto'")
    ap.add_argument("--workers", type=int, default=CFG["train"]["workers"])
    a = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available - refusing to train on CPU.")
        sys.exit(1)
    acquire_lock("stage2")
    set_seed()
    assert_no_leakage()

    log = p("reports") / "stage2_train.log"
    capture_logs(log)
    from ultralytics import YOLO

    s, t = CFG["train"]["stage2"], CFG["train"]
    optimizer, lr0 = s["optimizer"], s["lr0"]
    if a.force_paper_optimizer:
        optimizer, lr0 = "AdamW", 1.25e-3
    print(f"[stage2] optimizer path: {'forced AdamW lr0=1.25e-3' if a.force_paper_optimizer else 'auto'}")
    print("[stage2] WARNING: label_smoothing=0.05 is requested by the paper but is not an active "
          "Ultralytics 8.x training argument; it is passed for fidelity and has no effect.")
    if optimizer == "auto":
        print(f"[stage2] NOTE: configured lr0={s['lr0']} is ignored under optimizer=auto.")

    t0 = time.time()
    last = run_dir("stage2") / "weights" / "last.pt"
    if a.resume:
        YOLO(str(last)).train(resume=True)
    else:
        if run_dir("stage2").exists():
            print("runs/stage2 exists - use --resume or delete it first.")
            sys.exit(1)
        best1 = run_dir("stage1") / "weights" / "best.pt"
        if not best1.exists():
            print(f"missing {best1}; run stage 1 first.")
            sys.exit(1)
        kw = dict(
            data=str(p("yolo") / "data.yaml"), project=str(p("runs")), name="stage2", exist_ok=False,
            epochs=s["epochs"], patience=s["patience"], imgsz=t["imgsz"], batch=t["batch"],
            workers=a.workers, cache=t.get("cache", False), seed=CFG["seed"], deterministic=True,
            optimizer=optimizer, lr0=lr0, cos_lr=s["cos_lr"], lrf=s["lrf"],
            weight_decay=s["weight_decay"], warmup_epochs=s["warmup_epochs"],
            mosaic=s["mosaic"], mixup=s["mixup"], close_mosaic=s["close_mosaic"],
            hsv_h=s["hsv_h"], hsv_s=s["hsv_s"], hsv_v=s["hsv_v"],
            degrees=s["degrees"], shear=s["shear"], fliplr=s["fliplr"], flipud=s["flipud"],
            amp=True, plots=True, val=True,
        )
        try:
            YOLO(str(best1)).train(label_smoothing=s["label_smoothing"], **kw)
        except (SyntaxError, KeyError, TypeError) as e:
            print(f"[stage2] Ultralytics rejected label_smoothing ({e}); retrying without it.")
            import shutil
            shutil.rmtree(run_dir("stage2"), ignore_errors=True)
            YOLO(str(best1)).train(**kw)
    elapsed = time.time() - t0

    opt = parse_optimizer(log.read_text(encoding="utf-8", errors="ignore")) or {}
    meta_f = p("reports") / "stage2_meta.json"
    meta = json.load(open(meta_f)) if meta_f.exists() else {"train_seconds": 0}
    meta["train_seconds"] = meta.get("train_seconds", 0) + elapsed
    meta.update(opt)
    meta["forced_paper_optimizer"] = a.force_paper_optimizer
    json.dump(meta, open(meta_f, "w"), indent=2)
    ok = opt.get("optimizer") == "AdamW" and abs(opt.get("lr0", 0) - 1.25e-3) < 2e-4
    write_report("stage2_optimizer.txt",
                 f"path: {'forced' if a.force_paper_optimizer else 'auto'}\n"
                 f"applied: {json.dumps(opt)}\n"
                 f"matches paper (AdamW, lr0~1.25e-3): {ok}\n"
                 + ("" if ok else "Re-run with --force-paper-optimizer to match the paper.\n"))


if __name__ == "__main__":
    main()
