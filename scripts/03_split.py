"""Phase 3: leak-free seeded frame-level 80/20 split (output folders wiped every run)."""
import os
import random
import shutil

import pandas as pd
import yaml

from common import CFG, Checks, check_leakage, df_to_md, p, write_report


def link(src, dst):
    try:
        os.link(src, dst)          # hard link: no extra disk, raw files untouched
    except OSError:
        shutil.copy2(src, dst)


def main():
    stage, yolo = p("staging"), p("yolo")
    imgs = pd.read_csv(stage / "images.csv")
    # THE FIX: always clear output folders (original bug used exist_ok=True without clearing).
    for sub in ("images", "labels"):
        shutil.rmtree(yolo / sub, ignore_errors=True)
        for s in ("train", "val"):
            (yolo / sub / s).mkdir(parents=True)

    ids = sorted(imgs.image_id)
    random.Random(CFG["seed"]).shuffle(ids)
    n_train = int(round(0.8 * len(ids)))
    split = {i: "train" for i in ids[:n_train]} | {i: "val" for i in ids[n_train:]}
    imgs["split"] = imgs.image_id.map(split)

    for r in imgs.itertuples():
        link(r.path, yolo / "images" / r.split / f"{r.image_id}.jpg")
        link(stage / "labels" / f"{r.image_id}.txt", yolo / "labels" / r.split / f"{r.image_id}.txt")

    yaml.safe_dump({"path": str(yolo), "train": "images/train", "val": "images/val",
                    "nc": len(CFG["groups"]), "names": CFG["groups"]},
                   open(yolo / "data.yaml", "w"), sort_keys=False)
    imgs[["image_id", "site", "camera", "split"]].to_csv(p("reports") / "split_manifest.csv", index=False)

    sc = imgs.pivot_table(index="site", columns="split", values="image_id", aggfunc="size").reset_index()
    ref = CFG["paper"]["split_sites"]
    sc["paper_train"] = sc.site.map(lambda s: ref[s][0])
    sc["paper_val"] = sc.site.map(lambda s: ref[s][1])
    sc["diff_val"] = sc.val - sc.paper_val
    sc = sc.sort_values("train", ascending=False)
    sc.to_csv(p("reports") / "split_site_counts.csv", index=False)

    lk = check_leakage(yolo)
    tr = set(imgs.image_id[imgs.split == "train"])
    va = set(imgs.image_id[imgs.split == "val"])
    write_report("split.md", "# Leak-free split (seed 42, frame-level 80/20)\n\n" + df_to_md(sc) +
                 "\n\nPer-site counts differ slightly from the paper's re-drawn split because the paper's "
                 "exact shuffle order (file listing order before shuffling) is not recoverable; totals match.\n")
    print(sc.to_string(index=False))
    c = Checks("Phase 3 split")
    c.add("|train| == 6888", len(tr) == CFG["expected"]["train"], str(len(tr)))
    c.add("|val| == 1722", len(va) == CFG["expected"]["val"], str(len(va)))
    c.add("union == 8610", len(tr | va) == 8610)
    c.add("train ∩ val = ∅ (ids)", not (tr & va))
    c.add("filename overlap on disk == 0", not lk["name_overlap"], str(len(lk["name_overlap"])))
    c.add("MD5 overlap on disk == 0", not lk["md5_overlap"], str(len(lk["md5_overlap"])))
    c.add("disk counts match", (lk["n_train"], lk["n_val"]) == (6888, 1722), f"{lk['n_train']}/{lk['n_val']}")
    c.summary()


if __name__ == "__main__":
    main()
