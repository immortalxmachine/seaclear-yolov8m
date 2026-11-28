"""Collect every reproduced number vs the paper into reports/SUMMARY.md."""
import json
from pathlib import Path

import pandas as pd

from common import CFG, df_to_md, p, write_report

REP = p("reports")


def read(name):
    f = REP / name
    return pd.read_csv(f) if f.exists() else None


def main():
    parts = ["# Reproduction summary - ours vs paper\n",
             "All model metrics are **validation estimates** (val used for checkpoint selection; "
             "no held-out test set; frame-level split -> within-sequence estimates).\n"]
    for title, f in [("Table 1 - label space", "table1_label_space.csv"),
                     ("Split by site", "split_site_counts.csv"),
                     ("Near-duplicates", "near_duplicates_summary.csv"),
                     ("Table 3 - leakage effect", "table3_leakage_effect.csv"),
                     ("Table 4 - Stage 1 vs Stage 2", "table4_stage_comparison.csv"),
                     ("Table 5 - per group (Stage 2)", "table5_per_group.csv"),
                     ("Latency", "latency.csv")]:
        df = read(f)
        parts.append(f"## {title}\n\n" + (df_to_md(df) if df is not None else "_not produced yet_") + "\n")
    for n in ("stage1", "stage2"):
        mf = REP / f"{n}_meta.json"
        if mf.exists():
            m = json.load(open(mf))
            parts.append(f"- {n}: optimizer {m.get('optimizer')} lr0={m.get('lr0')} "
                         f"momentum={m.get('momentum')}, training {m.get('train_seconds', 0) / 3600:.2f} h, "
                         f"best epoch {m.get('best_epoch')}, epochs run {m.get('epochs_run')}")
    dev = REP / "deviations.md"
    parts.append("\n## Deviations\n\n" + (dev.read_text(encoding="utf-8") if dev.exists() else "_none recorded_"))
    write_report("SUMMARY.md", "\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
