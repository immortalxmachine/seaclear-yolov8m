"""Shared helpers: config, seeding, paths, leakage check, reporting."""
from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()


def p(key: str) -> Path:
    """Absolute path for a key in config.paths."""
    return ROOT / CFG["paths"][key]


def set_seed(seed: int | None = None) -> int:
    seed = CFG["seed"] if seed is None else seed
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(d: Path) -> list[Path]:
    return sorted(x for x in d.iterdir() if x.suffix.lower() in IMG_EXT) if d.exists() else []


def check_leakage(yolo_dir: Path | None = None, train="train", val="val", hashes=True) -> dict:
    """Exact filename + MD5 overlap between images/train and images/val."""
    yolo_dir = yolo_dir or p("yolo")
    tr = list_images(yolo_dir / "images" / train)
    va = list_images(yolo_dir / "images" / val)
    name_overlap = sorted({x.name for x in tr} & {x.name for x in va})
    md5_overlap = []
    if hashes:
        from tqdm import tqdm
        th = {md5(x): x.name for x in tqdm(tr, desc="md5 train", leave=False)}
        md5_overlap = sorted(
            (x.name, th[h]) for x in tqdm(va, desc="md5 val", leave=False) if (h := md5(x)) in th
        )
    return {"n_train": len(tr), "n_val": len(va),
            "name_overlap": name_overlap, "md5_overlap": md5_overlap}


def assert_no_leakage(yolo_dir: Path | None = None, hashes=True) -> dict:
    r = check_leakage(yolo_dir, hashes=hashes)
    n = len(r["name_overlap"]) + len(r["md5_overlap"])
    if n > 0:
        print(f"[LEAKAGE] ABORT: {len(r['name_overlap'])} filename / "
              f"{len(r['md5_overlap'])} MD5 overlaps between train and val")
        sys.exit(2)
    print(f"[LEAKAGE] PASS: train={r['n_train']} val={r['n_val']} overlap=0")
    return r


class Checks:
    """Collect PASS/FAIL checks and print a phase summary."""

    def __init__(self, phase: str):
        self.phase, self.rows = phase, []

    def add(self, name: str, ok: bool, detail: str = ""):
        self.rows.append((name, bool(ok), detail))
        return ok

    def summary(self, exit_on_fail=True) -> bool:
        print(f"\n===== {self.phase} verification =====")
        for n, ok, d in self.rows:
            print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f"  ({d})" if d else ""))
        allok = all(ok for _, ok, _ in self.rows)
        print(f"===== {self.phase}: {'PASS' if allok else 'FAIL'} =====\n")
        if not allok and exit_on_fail:
            sys.exit(1)
        return allok


def df_to_md(df) -> str:
    """Markdown table without requiring `tabulate`."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(name: str, text: str):
    out = p("reports") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[report] wrote {out.relative_to(ROOT)}")
