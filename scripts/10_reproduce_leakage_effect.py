"""Phase 8: deliberately simulate the original leak (val + 500 train images) -> paper Table 3."""
import os
import random
import shutil

import pandas as pd
import yaml

from common import CFG, df_to_md, list_images, p, set_seed, write_report


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build():
    clean, cont = p("yolo"), p("yolo_contaminated")
    shutil.rmtree(cont, ignore_errors=True)
    for sub in ("images", "labels"):
        (cont / sub / "val").mkdir(parents=True)
    val = list_images(clean / "images" / "val")
    train = list_images(clean / "images" / "train")
    extra = random.Random(CFG["seed"]).sample(train, 500)
    for im in val + extra:
        link(im, cont / "images" / "val" / im.name)
        lb = clean / "labels" / im.parent.name / (im.stem + ".txt")
        link(lb, cont / "labels" / "val" / lb.name)
    # train split points at the clean train set (needed only so the yaml is valid)
    d = {"path": str(cont), "train": str(clean / "images" / "train"), "val": "images/val",
         "nc": 4, "names": CFG["groups"]}
    yaml.safe_dump(d, open(cont / "data.yaml", "w"), sort_keys=False)
    n = len(list_images(cont / "images" / "val"))
    assert n == 2222, n
    return cont / "data.yaml"


def evaluate(model, data):
    m = model.val(data=str(data), split="val", imgsz=640, batch=CFG["train"]["batch"],
                  workers=CFG["eval"]["workers"],
                  conf=CFG["eval"]["conf"], iou=CFG["eval"]["iou"], plots=False, verbose=False)
    return {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50_95": m.box.map}


def main():
    set_seed()
    from ultralytics import YOLO
    data_c = build()  # train/val overlap is intentional here (simulated bug)
    model = YOLO(str(p("runs") / "stage2" / "weights" / "best.pt"))
    cont = evaluate(model, data_c)
    clean = evaluate(model, p("yolo") / "data.yaml")
    pc = CFG["paper"]["table3_contaminated"]
    pk = CFG["paper"]["table4_stage2"]
    rows = []
    for k in ("P", "R", "mAP50", "mAP50_95"):
        rows.append([k, cont[k], clean[k], clean[k] - cont[k], pc[k], pk[k], pk[k] - pc[k]])
    df = pd.DataFrame(rows, columns=["metric", "contaminated (2,222)", "clean (1,722)", "delta",
                                     "paper contaminated", "paper clean", "paper delta"])
    df.to_csv(p("reports") / "table3_leakage_effect.csv", index=False)
    write_report("table3_leakage_effect.md",
                 "# Table 3 - effect of train/val leakage (Stage 2, validation estimates)\n\n"
                 "The contaminated set = the 1,722 clean val images + 500 images sampled (seed 42) "
                 "from train. This *simulates* the original `exist_ok=True` bug; it does not recreate "
                 "the exact 500 images the bug duplicated. Delta = clean - contaminated.\n\n"
                 f"{df_to_md(df)}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
