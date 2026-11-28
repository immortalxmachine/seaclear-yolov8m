"""Phase 1: inspect COCO json -> categories, site-camera counts, per-image index with site."""
import json
import re
from collections import Counter

import pandas as pd

from common import CFG, Checks, df_to_md, p, write_report


def dataset_root():
    js = [j for j in p("raw").rglob("*.json")]
    assert len(js) == 1, f"expected one COCO json, found {js}"
    return js[0].parent, js[0]


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")


def build_index():
    """Map every COCO image to its site-camera folder via its (globally unique) filename."""
    root, jf = dataset_root()
    coco = json.load(open(jf, encoding="utf-8"))
    loc = {}
    for site_dir in sorted(x for x in root.iterdir() if x.is_dir()):
        for cam_dir in sorted(x for x in site_dir.iterdir() if x.is_dir()):
            for f in cam_dir.iterdir():
                assert f.name not in loc, f"duplicate filename across folders: {f.name}"
                loc[f.name] = (site_dir.name, cam_dir.name, f)
    rows = []
    for im in coco["images"]:
        site, cam, f = loc[im["file_name"]]
        rows.append({"coco_id": im["id"], "file_name": im["file_name"], "site": site, "camera": cam,
                     "image_id": f"{safe(site)}__{safe(cam)}__{safe(f.stem)}",
                     "path": str(f), "width": im["width"], "height": im["height"]})
    return coco, pd.DataFrame(rows)


def main():
    coco, idx = build_index()
    cnt = Counter(a["category_id"] for a in coco["annotations"])
    cats = pd.DataFrame([{"id": c["id"], "name": c["name"], "instances": cnt[c["id"]]}
                         for c in coco["categories"]]).sort_values("instances", ascending=False)
    cats.to_csv(p("reports") / "categories.csv", index=False)
    sc = idx.groupby(["site", "camera"]).size().reset_index(name="images")
    sc.to_csv(p("reports") / "site_camera_counts.csv", index=False)
    idx.to_csv(p("reports") / "image_index.csv", index=False)
    tail = cats[cats.instances < 20]
    write_report("inspect.md",
                 "# Dataset inspection\n\n## Categories (descending)\n\n" + df_to_md(cats) +
                 "\n\n## Images per site-camera folder\n\n" + df_to_md(sc) +
                 f"\n\n## Long tail (< 20 instances): {len(tail)} categories\n\n" + df_to_md(tail) + "\n")
    print(cats.to_string(index=False))
    print(sc.to_string(index=False))
    c = Checks("Phase 1 inspect")
    c.add("40 categories", len(cats) == 40, str(len(cats)))
    c.add("8610 images mapped to folders", len(idx) == 8610 and idx.image_id.is_unique, str(len(idx)))
    c.add("5 sites", set(idx.site) == set(CFG["expected"]["sites"]), str(sorted(set(idx.site))))
    c.add("long-tail categories flagged", True, ", ".join(tail.name))
    c.summary()


if __name__ == "__main__":
    main()
