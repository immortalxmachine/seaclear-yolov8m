"""Phase 10: pipeline overview, training curves, class distribution, near-dup histogram, samples."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import CFG, list_images, p

G = CFG["groups"]
COL = {"plastic": "#e8890c", "metal": "#7a8a99", "foam": "#c040c0", "other": "#3a9a5a"}
FIG = p("figures")
REP = p("reports")


def lr_schedule(args: dict, n_iter_per_epoch: int, lr0: float, epochs_run: int):
    """Per-epoch LR as Ultralytics applies it (cosine or linear to lr0*lrf, plus warmup ramp)."""
    E, lrf = int(args["epochs"]), float(args["lrf"])
    if args.get("cos_lr"):
        lf = lambda x: ((1 - math.cos(x * math.pi / E)) / 2) * (lrf - 1) + 1
    else:
        lf = lambda x: max(1 - x / E, 0) * (1.0 - lrf) + lrf
    xs = np.arange(epochs_run)
    ys = np.array([lr0 * lf(e) for e in xs])
    wu = max(round(float(args["warmup_epochs"])), 0)
    for e in range(min(wu, epochs_run)):
        ys[e] = np.interp(e + 1, [0, wu], [0, lr0 * lf(e)])
    return xs + 1, ys


def stage_info(name):
    d = p("runs") / name
    args = yaml.safe_load(open(d / "args.yaml")) if (d / "args.yaml").exists() else None
    res = pd.read_csv(d / "results.csv") if (d / "results.csv").exists() else None
    if res is not None:
        res.columns = [c.strip() for c in res.columns]
    meta_f = REP / f"{name}_meta.json"
    meta = json.load(open(meta_f)) if meta_f.exists() else {}
    return args, res, meta


def fig_training_curves():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    off = 0
    for name, ls in (("stage1", "-"), ("stage2", "--")):
        _, res, _ = stage_info(name)
        if res is None:
            continue
        ep = res["epoch"].values + off
        ax[0].plot(ep, res["train/box_loss"], ls, label=f"{name} train box")
        ax[0].plot(ep, res["val/box_loss"], ls, label=f"{name} val box")
        ax[1].plot(ep, res["metrics/mAP50(B)"], ls, label=f"{name} mAP50")
        ax[1].plot(ep, res["metrics/mAP50-95(B)"], ls, label=f"{name} mAP50-95")
        lrcol = [c for c in res.columns if c.startswith("lr/pg0")][0]
        ax[2].plot(ep, res[lrcol], ls, label=f"{name} lr (logged)")
        off = ep.max()
    ax[0].set(title="Box loss", xlabel="cumulative epoch")
    ax[1].set(title="Validation mAP", xlabel="cumulative epoch")
    ax[2].set(title="Learning rate", xlabel="cumulative epoch", yscale="log")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=300)
    plt.close(fig)


def fig_class_distribution():
    cats = pd.read_csv(REP / "category_groups.csv")
    fig, ax = plt.subplots(figsize=(14, 5))
    cats = cats.sort_values("instances", ascending=False)
    ax.bar(cats["name"], cats["instances"], color=[COL[g] for g in cats["group"]])
    ax.set_yscale("log")
    ax.set_ylabel("instances (log)")
    ax.set_title("SeaClear category instance counts, coloured by consolidated group")
    plt.setp(ax.get_xticklabels(), rotation=75, ha="right", fontsize=8)
    for g in G:
        ax.bar(0, 0, color=COL[g], label=g)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png", dpi=300)
    plt.close(fig)


def fig_near_dup_hist():
    nd = pd.read_csv(REP / "near_duplicates.csv")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bins = np.arange(0, nd.nn_dist.max() + 2) - 0.5
    sites = nd.site.value_counts().index.tolist()
    ax.hist([nd[nd.site == s].nn_dist for s in sites], bins=bins, stacked=True, label=sites)
    for t in (4, 8, 10):
        ax.axvline(t + 0.5, ls="--", color="grey", lw=1)
    ax.set(xlabel="Hamming distance to nearest train frame (64-bit pHash)", ylabel="val frames",
           title=f"Near-duplicate distances (median {nd.nn_dist.median():.0f} bits)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "near_duplicate_hist.png", dpi=300)
    plt.close(fig)


def fig_samples():
    from ultralytics import YOLO
    import cv2
    w = p("runs") / "stage2" / "weights" / "best.pt"
    if not w.exists():
        return
    model = YOLO(str(w))
    man = pd.read_csv(REP / "split_manifest.csv")
    va = man[man.split == "val"]
    picks = va.groupby("site").sample(n=1, random_state=CFG["seed"]).image_id.tolist()[:6]
    fig, ax = plt.subplots(2, 3, figsize=(18, 7))
    for a, iid in zip(ax.flat, picks):
        r = model.predict(str(p("yolo") / "images" / "val" / f"{iid}.jpg"), imgsz=640,
                          conf=CFG["infer"]["conf"], iou=CFG["infer"]["iou"], verbose=False)[0]
        a.imshow(cv2.cvtColor(r.plot(line_width=3), cv2.COLOR_BGR2RGB))
        a.set_title(iid, fontsize=8)
        a.axis("off")
    for a in list(ax.flat)[len(picks):]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "sample_detections.png", dpi=300)
    plt.close(fig)


def fig_overview():
    t1 = pd.read_csv(REP / "table1_label_space.csv")
    man = pd.read_csv(REP / "split_manifest.csv")
    ev = json.load(open(REP / "eval_summary.json")) if (REP / "eval_summary.json").exists() else None
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3)

    a = fig.add_subplot(gs[0, 0]); a.axis("off")
    a.set_title("1. Dataset (SeaClear)", loc="left", fontweight="bold")
    a.text(0, 0.9, f"{len(man):,} images (1920x1080)\n{int(t1.instances.sum()):,} boxes\n"
           f"{int(t1.source_cats.sum())} source categories\n5 sites: "
           + ", ".join(man.site.value_counts().index), va="top", fontsize=12)

    a = fig.add_subplot(gs[0, 1])
    a.set_title("2. 40 -> 4 keyword consolidation", loc="left", fontweight="bold")
    a.pie(t1.instances, labels=[f"{g}\n{v / t1.instances.sum() * 100:.1f}%" for g, v in
                               zip(t1.group, t1.instances)],
          colors=[COL[g] for g in t1.group], startangle=90, wedgeprops={"edgecolor": "w"})

    a = fig.add_subplot(gs[0, 2]); a.axis("off")
    a.set_title("3. Leak-free split (seed 42)", loc="left", fontweight="bold")
    lk = (REP / "leakage_audit.md").read_text() if (REP / "leakage_audit.md").exists() else ""
    a.text(0, 0.9, f"train {int((man.split == 'train').sum()):,} / val {int((man.split == 'val').sum()):,}\n"
           "frame-level 80/20\n\nOriginal bug: val 2,222 (500 leaked)\nFixed: filename + MD5 overlap = 0\n"
           + ("\n".join(l for l in lk.splitlines() if "overlap" in l)), va="top", fontsize=12)

    a = fig.add_subplot(gs[1, :2])
    a.set_title("4. Applied LR schedules", loc="left", fontweight="bold")
    off = 0
    for name in ("stage1", "stage2"):
        args, res, meta = stage_info(name)
        if args is None or "lr0" not in meta:
            continue
        n_ep = len(res) if res is not None else int(args["epochs"])
        x, y = lr_schedule(args, 0, meta["lr0"], n_ep)
        a.plot(x + off, y, lw=2, label=f"{name}: {meta.get('optimizer')} lr0={meta['lr0']:.2e}")
        off += n_ep
    a.set(xlabel="cumulative epoch", ylabel="lr", yscale="log")
    a.grid(alpha=0.3)
    a.legend()

    a = fig.add_subplot(gs[1, 2]); a.axis("off")
    a.set_title("5. Results (val estimates)", loc="left", fontweight="bold")
    if ev:
        s1, s2 = ev["stage1"], ev["stage2"]
        a.text(0, 0.9, "            S1      S2\n" + "\n".join(
            f"{k:<9} {s1[k]:.4f}  {s2[k]:.4f}" for k in ("P", "R", "mAP50", "mAP50_95"))
            + f"\n\nF1 peak {ev['f1_peak']:.2f} @ conf {ev['f1_peak_conf']:.2f}",
            va="top", family="monospace", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_pipeline_overview.png", dpi=300)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_class_distribution, fig_near_dup_hist, fig_training_curves, fig_overview, fig_samples):
        try:
            f()
            print(f"[fig] {f.__name__} ok")
        except Exception as e:
            print(f"[fig] {f.__name__} FAILED: {e!r}")


if __name__ == "__main__":
    main()
