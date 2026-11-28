"""Phase 4b: 64-bit pHash nearest-train Hamming distance for every val frame."""
from concurrent.futures import ThreadPoolExecutor

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from common import CFG, Checks, df_to_md, p, write_report


def phash64(path) -> np.uint64:
    with Image.open(path) as im:
        h = imagehash.phash(im, hash_size=8).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in h), 2))


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(x, axis=-1).sum(-1)


def main():
    man = pd.read_csv(p("reports") / "split_manifest.csv")
    yolo = p("yolo")
    man["path"] = [str(yolo / "images" / s / f"{i}.jpg") for i, s in zip(man.image_id, man.split)]
    cache = p("reports") / "phash_cache.csv"
    if cache.exists():
        c = pd.read_csv(cache, dtype={"phash": str})
        hmap = dict(zip(c.image_id, c.phash))
    else:
        hmap = {}
    todo = [r for r in man.itertuples() if r.image_id not in hmap]
    if todo:
        with ThreadPoolExecutor(8) as ex:
            for r, h in zip(todo, tqdm(ex.map(lambda r: phash64(r.path), todo), total=len(todo), desc="phash")):
                hmap[r.image_id] = format(int(h), "016x")
        pd.DataFrame({"image_id": list(hmap), "phash": list(hmap.values())}).to_csv(cache, index=False)
    man["h"] = [np.uint64(int(hmap[i], 16)) for i in man.image_id]

    tr = man[man.split == "train"].reset_index(drop=True)
    va = man[man.split == "val"].reset_index(drop=True)
    th = np.array(tr.h.values, dtype=np.uint64)
    vh = np.array(va.h.values, dtype=np.uint64)
    dmin, argmin = np.empty(len(vh), int), np.empty(len(vh), int)
    for s in range(0, len(vh), 128):
        d = popcount64(np.bitwise_xor(vh[s:s + 128, None], th[None, :]))
        dmin[s:s + 128] = d.min(1)
        argmin[s:s + 128] = d.argmin(1)
    va["nn_dist"], va["nn_train"] = dmin, tr.image_id.values[argmin]
    va[["image_id", "site", "nn_train", "nn_dist"]].to_csv(p("reports") / "near_duplicates.csv", index=False)

    pr = CFG["paper"]["near_dup"]
    def pct(s, t): return 100 * (s <= t).mean()
    overall = pd.DataFrame([
        ["median distance (bits)", float(np.median(dmin)), pr["median"]],
        ["% val <= 4 bits", pct(va.nn_dist, 4), pr["le4"]],
        ["% val <= 8 bits", pct(va.nn_dist, 8), pr["le8"]],
        ["% val <= 10 bits", pct(va.nn_dist, 10), pr["le10"]],
    ], columns=["metric", "ours", "paper"])
    site = va.groupby("site").nn_dist.agg(
        n="size", median="median",
        le4=lambda s: pct(s, 4), le8=lambda s: pct(s, 8), le10=lambda s: pct(s, 10)).reset_index()
    site["paper_le10"] = site.site.map(lambda s: pr["site_le10"].get(s, ""))
    site.to_csv(p("reports") / "near_duplicates_by_site.csv", index=False)

    # example pair: smallest non-zero-ish distance, prefer 2 bits as in paper
    cand = va[va.nn_dist == 2]
    ex = (cand if len(cand) else va.sort_values("nn_dist")).iloc[0]
    figs = p("figures")
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for a, (iid, split) in zip(ax, [(ex.image_id, "val"), (ex.nn_train, "train")]):
        a.imshow(Image.open(yolo / "images" / split / f"{iid}.jpg"))
        a.set_title(f"{split}: {iid}", fontsize=8)
        a.axis("off")
    fig.suptitle(f"Nearest train frame to a val frame: Hamming distance {ex.nn_dist} bits (64-bit pHash)")
    fig.tight_layout()
    fig.savefig(figs / "near_duplicate_example.png", dpi=300)
    plt.close(fig)

    write_report("near_duplicates.md",
                 "# Near-duplicate audit (64-bit pHash, val -> nearest train)\n\n"
                 "Frame-level random splitting puts consecutive video frames on both sides, so the "
                 "reported metrics are *within-sequence* estimates.\n\n"
                 + df_to_md(overall) + "\n\n## By site (% val within threshold)\n\n" + df_to_md(site)
                 + f"\n\nExample pair: `{ex.image_id}` (val) vs `{ex.nn_train}` (train), "
                 f"{ex.nn_dist} bits - see `figures/near_duplicate_example.png`.\n")
    print(overall.to_string(index=False))
    print(site.to_string(index=False))
    c = Checks("Phase 4b near-duplicate audit")
    c.add("all val frames hashed", len(va) == CFG["expected"]["val"], str(len(va)))
    c.add("median within +-4 bits of paper", abs(np.median(dmin) - pr["median"]) <= 4,
          f"{np.median(dmin)} vs {pr['median']}")
    c.summary(exit_on_fail=False)


if __name__ == "__main__":
    main()
