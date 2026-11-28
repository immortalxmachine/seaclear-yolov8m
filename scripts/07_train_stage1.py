"""Phase 5: Stage-1 transfer learning from COCO-pretrained yolov8m.pt."""
import argparse
import json
import sys
import time

import torch

from common import CFG, ROOT, assert_no_leakage, p, set_seed, write_report
from train_utils import acquire_lock, capture_logs, parse_optimizer, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="resume runs/stage1/weights/last.pt")
    ap.add_argument("--workers", type=int, default=CFG["train"]["workers"])
    a = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available - refusing to train on CPU.")
        sys.exit(1)
    acquire_lock("stage1")
    set_seed()
    assert_no_leakage()

    log = p("reports") / "stage1_train.log"
    capture_logs(log)
    from ultralytics import YOLO

    t0 = time.time()
    last = run_dir("stage1") / "weights" / "last.pt"
    if a.resume:
        if not last.exists():
            print(f"no checkpoint at {last}")
            sys.exit(1)
        YOLO(str(last)).train(resume=True)
    else:
        if run_dir("stage1").exists():
            print("runs/stage1 exists - use --resume or delete it first.")
            sys.exit(1)
        s = CFG["train"]["stage1"]
        t = CFG["train"]
        YOLO("yolov8m.pt").train(
            data=str(p("yolo") / "data.yaml"), project=str(p("runs")), name="stage1", exist_ok=False,
            epochs=s["epochs"], patience=s["patience"], imgsz=t["imgsz"], batch=t["batch"],
            workers=a.workers, cache=t.get("cache", False), seed=CFG["seed"], deterministic=True,
            optimizer=s["optimizer"], cos_lr=s["cos_lr"], lrf=s["lrf"],
            weight_decay=s["weight_decay"], warmup_epochs=s["warmup_epochs"],
            mosaic=s["mosaic"], mixup=s["mixup"], close_mosaic=s["close_mosaic"],
            hsv_h=s["hsv_h"], hsv_s=s["hsv_s"], hsv_v=s["hsv_v"],
            degrees=s["degrees"], shear=s["shear"], fliplr=s["fliplr"], flipud=s["flipud"],
            amp=True, plots=True, val=True,
        )
    elapsed = time.time() - t0

    opt = parse_optimizer(log.read_text(encoding="utf-8", errors="ignore")) or {}
    meta_f = p("reports") / "stage1_meta.json"
    meta = json.load(open(meta_f)) if meta_f.exists() else {"train_seconds": 0}
    meta["train_seconds"] = meta.get("train_seconds", 0) + elapsed
    meta.update(opt)
    json.dump(meta, open(meta_f, "w"), indent=2)
    write_report("stage1_optimizer.txt",
                 "optimizer='auto' was requested: Ultralytics ignores configured lr0/momentum and\n"
                 "chooses them itself. Values actually applied (parsed from the training log):\n"
                 f"{json.dumps(opt, indent=2)}\n")


if __name__ == "__main__":
    main()
