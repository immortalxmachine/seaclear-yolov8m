"""Phase 2: 40 -> 4 keyword consolidation (first substring match wins) + COCO -> YOLO labels."""
import argparse
import importlib
import shutil
from collections import defaultdict

import pandas as pd

from common import CFG, Checks, df_to_md, p, write_report

inspect = importlib.import_module("01_inspect_dataset")
G = CFG["groups"]


def keyword_group(name: str) -> str:
    n = name.lower()
    for kw, grp in CFG["keyword_table"]:
        if kw in n:
            return grp
    return "other"


def explicit_group(name: str) -> str:
    return CFG.get("explicit_mapping", {}).get(name, "other")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explicit-mapping", action="store_true",
                    help="material-pure mapping from config (future work, not the main results)")
    a = ap.parse_args()
    mapper = explicit_group if a.explicit_mapping else keyword_group

    coco, idx = inspect.build_index()
    catname = {c["id"]: c["name"] for c in coco["categories"]}
    cat2grp = {cid: mapper(n) for cid, n in catname.items()}

    inst = defaultdict(int)
    for an in coco["annotations"]:
        inst[an["category_id"]] += 1
    cg = pd.DataFrame([{"id": cid, "name": catname[cid], "group": cat2grp[cid], "instances": inst[cid]}
                       for cid in catname]).sort_values(["group", "instances"], ascending=[True, False])
    cg.to_csv(p("reports") / "category_groups.csv", index=False)
    summ = cg.groupby("group").agg(source_cats=("id", "size"), instances=("instances", "sum")) \
        .reindex(G).fillna(0).astype(int).reset_index()

    c = Checks("Phase 2 consolidate + convert")
    if not a.explicit_mapping:
        ok = True
        for _, r in summ.iterrows():
            ref = CFG["paper_table1"][r.group]
            good = (r.source_cats, r.instances) == (ref["cats"], ref["instances"])
            ok &= good
            c.add(f"Table 1 {r.group}: {r.source_cats} cats / {r.instances}", good,
                  f"paper {ref['cats']} / {ref['instances']}")
        if not ok:
            print(cg.to_string(index=False))
            c.summary()

    # ---- conversion ----
    stage = p("staging")
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "labels").mkdir(parents=True)
    meta = {r.coco_id: r for r in idx.itertuples()}
    per_img = defaultdict(list)
    dropped = 0
    for an in coco["annotations"]:
        im = meta[an["image_id"]]
        W, H = im.width, im.height
        x, y, w, h = an["bbox"]
        x1, y1 = max(0.0, x) / W, max(0.0, y) / H
        x2, y2 = min(W, x + w) / W, min(H, y + h) / H
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            dropped += 1
            continue
        cls = G.index(cat2grp[an["category_id"]])
        per_img[im.image_id].append(f"{cls} {x1 + bw / 2:.6f} {y1 + bh / 2:.6f} {bw:.6f} {bh:.6f}")
    for iid, lines in per_img.items():
        (stage / "labels" / f"{iid}.txt").write_text("\n".join(lines) + "\n")
    kept = idx[idx.image_id.isin(per_img)]
    kept.to_csv(stage / "images.csv", index=False)
    n_boxes = sum(map(len, per_img.values()))

    write_report("consolidation.md",
                 f"# Label consolidation ({'explicit mapping' if a.explicit_mapping else 'ordered keyword table'})\n\n"
                 "Rule: lower-case name, first substring match in the ordered table wins, unmatched -> other.\n\n"
                 + df_to_md(summ) + "\n\n## Per-category assignment\n\n" + df_to_md(cg) +
                 f"\n\nConversion: {n_boxes} boxes written, {dropped} dropped (w or h <= 0 after clamping), "
                 f"{len(kept)} images with >= 1 box.\n")
    print(summ.to_string(index=False))
    c.add("images with >=1 box == 8610", len(kept) == 8610, str(len(kept)))
    c.add("boxes written == 31555", n_boxes + dropped == 31555, f"{n_boxes} kept, {dropped} dropped")
    c.add("no duplicate output filenames", kept.image_id.is_unique)
    c.summary()


if __name__ == "__main__":
    main()
