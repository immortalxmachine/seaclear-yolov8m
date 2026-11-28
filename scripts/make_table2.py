"""Paper Table 2: configured vs actually applied training settings for both stages."""
import json

import pandas as pd
import yaml

from common import CFG, df_to_md, p, write_report

KEYS = ["epochs", "patience", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum", "cos_lr",
        "weight_decay", "warmup_epochs", "mosaic", "mixup", "close_mosaic", "hsv_h", "hsv_s", "hsv_v",
        "degrees", "shear", "fliplr", "flipud", "label_smoothing", "amp", "seed", "deterministic"]
PAPER = {"stage1": {"optimizer": "auto -> SGD-type (MuSGD)", "lr0": "~1e-2", "momentum": 0.9,
                    "time": "5.49 h (stop ep 46, best ep 26)"},
         "stage2": {"optimizer": "auto -> AdamW", "lr0": "1.25e-3 -> 1.25e-5", "time": ""}}


def stage(name):
    d = p("runs") / name
    args = yaml.safe_load(open(d / "args.yaml")) if (d / "args.yaml").exists() else {}
    mf = p("reports") / f"{name}_meta.json"
    meta = json.load(open(mf)) if mf.exists() else {}
    res = pd.read_csv(d / "results.csv") if (d / "results.csv").exists() else None
    if res is not None:
        res.columns = [c.strip() for c in res.columns]
        meta["epochs_run"] = int(res.epoch.max())
        fit = 0.1 * res["metrics/mAP50(B)"] + 0.9 * res["metrics/mAP50-95(B)"]
        meta["best_epoch"] = int(res.epoch[fit.idxmax()])
        json.dump(meta, open(mf, "w"), indent=2)
    return args, meta


def main():
    rows = []
    info = {n: stage(n) for n in ("stage1", "stage2")}
    for k in KEYS:
        row = {"setting": k}
        for n in ("stage1", "stage2"):
            args, meta = info[n]
            row[f"{n} configured"] = CFG["train"][n].get(k, CFG["train"].get(k, args.get(k, "")))
            applied = args.get(k, "")
            if k in ("optimizer", "lr0", "momentum") and meta.get(k) is not None:
                applied = meta[k]
            row[f"{n} applied"] = applied
            row[f"{n} paper"] = PAPER[n].get(k, "")
        rows.append(row)
    for label, key in (("epochs run", "epochs_run"), ("best epoch", "best_epoch")):
        rows.append({"setting": label, **{f"{n} applied": info[n][1].get(key, "") for n in info}})
    rows.append({"setting": "training time",
                 **{f"{n} applied": f"{info[n][1].get('train_seconds', 0) / 3600:.2f} h" for n in info},
                 **{f"{n} paper": PAPER[n]["time"] for n in info}})
    df = pd.DataFrame(rows).fillna("")
    df.to_csv(p("reports") / "table2_training_config.csv", index=False)
    write_report("table2_training_config.md",
                 "# Table 2 - training configuration (configured vs applied)\n\n"
                 "Under `optimizer=auto`, Ultralytics picks the optimizer, lr0 and momentum itself "
                 "(SGD when iterations > 10k, otherwise AdamW with lr0 = 0.002*5/(4+nc)), ignoring the "
                 "configured lr0. `label_smoothing` is not applied by Ultralytics 8.x.\n\n" + df_to_md(df) + "\n")


if __name__ == "__main__":
    main()
