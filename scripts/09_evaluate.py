"""Phase 7: re-validate stored checkpoints -> Tables 4/5, Fig 3 (PR + F1), Fig 4 (confusion)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import CFG, assert_no_leakage, df_to_md, p, set_seed, write_report

G = CFG["groups"]
DISCLAIMER = ("> All numbers are **validation estimates**: the 1,722-image val set was also used for "
              "checkpoint selection and there is no held-out test set.\n\n")


def validate(weights, name):
    from ultralytics import YOLO
    m = YOLO(str(weights)).val(
        data=str(p("yolo") / "data.yaml"), split="val", imgsz=640, batch=CFG["train"]["batch"],
        workers=CFG["eval"]["workers"],
        conf=CFG["eval"]["conf"], iou=CFG["eval"]["iou"], plots=True,
        project=str(p("runs")), name=f"val_{name}", exist_ok=True, verbose=False)
    return m


def main():
    set_seed()
    assert_no_leakage()
    figs = p("figures")
    figs.mkdir(parents=True, exist_ok=True)
    m1 = validate(p("runs") / "stage1" / "weights" / "best.pt", "stage1")
    m2 = validate(p("runs") / "stage2" / "weights" / "best.pt", "stage2")

    # ---------- Table 4 ----------
    def agg(m):
        return {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50_95": m.box.map}
    a1, a2 = agg(m1), agg(m2)
    p1, p2 = CFG["paper"]["table4_stage1"], CFG["paper"]["table4_stage2"]
    t4 = pd.DataFrame([[k, a1[k], a2[k], a2[k] - a1[k], p1[k], p2[k], p2[k] - p1[k]]
                       for k in ("P", "R", "mAP50", "mAP50_95")],
                      columns=["metric", "stage1", "stage2", "gain", "paper stage1", "paper stage2",
                               "paper gain"])
    t4.to_csv(p("reports") / "table4_stage_comparison.csv", index=False)
    write_report("table4_stage_comparison.md",
                 "# Table 4 - Stage 1 vs Stage 2 (1,722 val images)\n\n" + DISCLAIMER + df_to_md(t4) + "\n")

    # ---------- Table 5 ----------
    b = m2.box
    idx = list(b.ap_class_index)
    rows = []
    for gi, g in enumerate(G):
        if gi not in idx:
            rows.append([g, np.nan, np.nan, np.nan, np.nan, np.nan])
            continue
        k = idx.index(gi)
        P, R = float(b.p[k]), float(b.r[k])
        rows.append([g, P, R, float(b.ap50[k]), float(b.ap[k]), float(b.f1[k])])
    t5 = pd.DataFrame(rows, columns=["group", "P", "R", "AP50", "AP50_95", "F1"])
    t5.loc[len(t5)] = ["mean", t5.P.mean(), t5.R.mean(), t5.AP50.mean(), t5.AP50_95.mean(), t5.F1.mean()]
    t5.to_csv(p("reports") / "table5_per_group.csv", index=False)
    write_report("table5_per_group.md",
                 "# Table 5 - per-group results, Stage 2\n\n" + DISCLAIMER +
                 "P/R/F1 are at Ultralytics' max-mean-F1 confidence.\n\n" + df_to_md(t5) + "\n")

    # ---------- Fig 3: PR + F1-confidence ----------
    px = np.asarray(b.px)
    prec = np.asarray(b.prec_values)          # (nc, 1000) precision over recall grid px
    f1c = np.asarray(b.f1_curve)              # (nc, 1000) F1 over confidence grid px
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for k, gi in enumerate(idx):
        ax[0].plot(px, prec[k], lw=1.4, label=f"{G[gi]} AP50={b.ap50[k]:.3f}")
        ax[1].plot(px, f1c[k], lw=1.4, label=G[gi])
    ax[0].plot(px, prec.mean(0), lw=3, color="k", label=f"mean mAP50={b.map50:.3f}")
    mf1 = f1c.mean(0)
    pk = int(mf1.argmax())
    ax[1].plot(px, mf1, lw=3, color="k", label=f"mean F1={mf1[pk]:.2f} @ conf {px[pk]:.2f}")
    ax[1].axvline(px[pk], ls="--", color="grey", lw=1)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="PR curves (IoU 0.5)", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].set(xlabel="Confidence", ylabel="F1", title="F1 vs confidence", xlim=(0, 1), ylim=(0, 1.02))
    for x_ in ax:
        x_.legend(loc="lower left", fontsize=9)
        x_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "fig3_pr_f1.png", dpi=300)
    plt.close(fig)

    # ---------- Fig 4: confusion matrix ----------
    cm = np.asarray(m2.confusion_matrix.matrix)   # rows = predicted, cols = true; last = background
    labels = G + ["background"]
    col_sum = cm.sum(0, keepdims=True)
    cmn = np.divide(cm, col_sum, out=np.zeros_like(cm, dtype=float), where=col_sum > 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels,
                vmin=0, vmax=1, ax=ax, cbar_kws={"label": "fraction of true column"})
    ax.set(xlabel="True", ylabel="Predicted", title="Normalised confusion matrix (Stage 2)")
    fig.tight_layout()
    fig.savefig(figs / "fig4_confusion.png", dpi=300)
    plt.close(fig)

    nc = len(G)
    fp_col = cm[:nc, nc]                         # predictions on background (false positives)
    fp_share = fp_col / fp_col.sum() if fp_col.sum() else fp_col
    missed = cm[nc, :nc] / cm[:, :nc].sum(0)     # GT matched to nothing
    inter = [(G[i], G[j], float(cmn[i, j])) for i in range(nc) for j in range(nc) if i != j and cmn[i, j] >= 0.01]
    cm_df = pd.DataFrame(cm, index=[f"pred_{l}" for l in labels], columns=[f"true_{l}" for l in labels])
    cm_df.to_csv(p("reports") / "confusion_matrix_raw.csv")
    fpdf = pd.DataFrame({"group": G, "fp_share": fp_share, "missed_rate": missed})
    fpdf.to_csv(p("reports") / "confusion_summary.csv", index=False)
    pf = CFG["paper"]["fp_share"]
    write_report("fig4_confusion_summary.md",
                 "# Fig 4 - confusion summary (Stage 2)\n\n" + DISCLAIMER +
                 df_to_md(fpdf) + f"\n\nPaper FP shares: other {pf['other']}, plastic {pf['plastic']}.\n\n"
                 "Inter-group confusions >= 1% of the true column (pred, true, fraction):\n\n" +
                 "\n".join(f"- {a} <- {t}: {v:.3f}" for a, t, v in inter) + "\n")

    pf1 = CFG["paper"]["f1_peak"]
    out = {"stage1": a1, "stage2": a2, "f1_peak": float(mf1[pk]), "f1_peak_conf": float(px[pk]),
           "paper_f1_peak": pf1, "fp_share": dict(zip(G, map(float, fp_share))),
           "missed_rate": dict(zip(G, map(float, missed)))}
    json.dump(out, open(p("reports") / "eval_summary.json", "w"), indent=2)
    print(t4.to_string(index=False))
    print(t5.to_string(index=False))
    print(f"F1 peak {mf1[pk]:.3f} @ conf {px[pk]:.2f} (paper {pf1['f1']} @ {pf1['conf']})")


if __name__ == "__main__":
    main()
