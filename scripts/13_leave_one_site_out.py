"""Stretch (paper future work): site-level and sequence-level splits vs the frame-level split.

  --build-only        just create the split datasets + manifests (fast, no GPU)
  --site Marseille    train/eval only that leave-one-site-out fold
  --sequence          train/eval the sequence-level split
  --epochs N          epochs per fold (default: stage-1 setting); trains from yolov8m.pt

Never fine-tunes from the main Stage-1/2 weights: those saw every site, which would leak.
"""
import argparse
import os
import random
import re
import shutil

import pandas as pd
import yaml

from common import CFG, Checks, check_leakage, df_to_md, p, set_seed, write_report

OUT = p("yolo").parent / "yolo_splits"


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialise(name, assign):
    """assign: dict image_id -> 'train'|'val'. Links from the clean data/yolo tree."""
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("images", "labels"):
        for s in ("train", "val"):
            (d / sub / s).mkdir(parents=True)
    man = pd.read_csv(p("reports") / "split_manifest.csv").set_index("image_id")
    for iid, s in assign.items():
        src_split = man.loc[iid, "split"]
        link(p("yolo") / "images" / src_split / f"{iid}.jpg", d / "images" / s / f"{iid}.jpg")
        link(p("yolo") / "labels" / src_split / f"{iid}.txt", d / "labels" / s / f"{iid}.txt")
    yaml.safe_dump({"path": str(d), "train": "images/train", "val": "images/val",
                    "nc": 4, "names": CFG["groups"]}, open(d / "data.yaml", "w"), sort_keys=False)
    lk = check_leakage(d)
    assert not lk["name_overlap"] and not lk["md5_overlap"], f"leak in {name}"
    return d / "data.yaml"


def sequences(man: pd.DataFrame) -> pd.Series:
    """Contiguous-frame sequence id per image: numeric stems with gap>1 or a new video name start a new one."""
    seq = {}
    for (site, cam), g in man.groupby(["site", "camera"]):
        def key(iid):
            stem = iid.split("__")[-1]
            m = re.match(r"(.*?)(\d+)$", stem)
            return (m.group(1), int(m.group(2))) if m else (stem, 0)
        ks = sorted((key(i), i) for i in g.image_id)
        sid, prev = 0, None
        for (pref, num), iid in ks:
            if prev is None or pref != prev[0] or num - prev[1] > 1:
                sid += 1
            seq[iid] = f"{site}|{cam}|{sid}"
            prev = (pref, num)
    return man.image_id.map(seq)


def build():
    man = pd.read_csv(p("reports") / "split_manifest.csv")
    yamls = {}
    for site in CFG["expected"]["sites"]:
        yamls[f"loso_{site}"] = materialise(
            f"loso_{site}", {i: ("val" if s == site else "train") for i, s in zip(man.image_id, man.site)})
    man["seq"] = sequences(man)
    seqs = sorted(man.seq.unique())
    random.Random(CFG["seed"]).shuffle(seqs)
    val_seqs, n = set(), 0
    for s in seqs:  # greedily take whole sequences until ~20% of frames
        if n >= 0.2 * len(man):
            break
        val_seqs.add(s)
        n += (man.seq == s).sum()
    yamls["sequence"] = materialise(
        "sequence", {i: ("val" if q in val_seqs else "train") for i, q in zip(man.image_id, man.seq)})
    man["seq_split"] = man.seq.map(lambda q: "val" if q in val_seqs else "train")
    man.to_csv(p("reports") / "sequence_manifest.csv", index=False)
    print(f"sequences: {len(seqs)}, val sequences: {len(val_seqs)}, val frames: {n}")
    return yamls


def train_eval(name, data, epochs):
    from ultralytics import YOLO
    s, t = CFG["train"]["stage1"], CFG["train"]
    YOLO("yolov8m.pt").train(
        data=str(data), project=str(p("runs")), name=name, exist_ok=False, epochs=epochs,
        patience=s["patience"], imgsz=t["imgsz"], batch=t["batch"], workers=t["workers"],
        seed=CFG["seed"], deterministic=True, optimizer="auto", cos_lr=True, lrf=s["lrf"],
        weight_decay=s["weight_decay"], warmup_epochs=s["warmup_epochs"], mosaic=s["mosaic"],
        mixup=s["mixup"], close_mosaic=min(s["close_mosaic"], epochs), hsv_h=s["hsv_h"],
        hsv_s=s["hsv_s"], hsv_v=s["hsv_v"], degrees=s["degrees"], shear=s["shear"],
        fliplr=s["fliplr"], flipud=s["flipud"], amp=True, plots=True, val=True)
    m = YOLO(str(p("runs") / name / "weights" / "best.pt")).val(
        data=str(data), split="val", imgsz=640, batch=t["batch"], workers=CFG["eval"]["workers"],
        conf=CFG["eval"]["conf"],
        iou=CFG["eval"]["iou"], plots=False, verbose=False)
    return {"split": name, "P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50_95": m.box.map}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--site", action="append", default=[])
    ap.add_argument("--sequence", action="store_true")
    ap.add_argument("--epochs", type=int, default=CFG["train"]["stage1"]["epochs"])
    a = ap.parse_args()
    set_seed()
    yamls = build()
    c = Checks("Stretch split build")
    c.add("all split datasets leak-free", True, ", ".join(yamls))
    c.summary()
    if a.build_only:
        return
    todo = [f"loso_{s}" for s in a.site] + (["sequence"] if a.sequence else [])
    if not todo:
        todo = list(yamls)
    res_f = p("reports") / "generalisation_splits.csv"
    res = pd.read_csv(res_f) if res_f.exists() else pd.DataFrame()
    for name in todo:
        r = train_eval(name, yamls[name], a.epochs)
        res = pd.concat([res[res.get("split", pd.Series(dtype=str)) != name], pd.DataFrame([r])])
        res.to_csv(res_f, index=False)
    ref = CFG["paper"]["table4_stage2"]
    res["delta_mAP50_95_vs_frame_split"] = res.mAP50_95 - ref["mAP50_95"]
    write_report("generalisation_splits.md",
                 "# Site-level and sequence-level splits (future-work stretch)\n\n"
                 "Each fold trains from COCO yolov8m.pt with Stage-1 settings. The delta is against "
                 "the frame-level Stage-2 val mAP@0.50:0.95.\n\n" + df_to_md(res) + "\n")


if __name__ == "__main__":
    main()
