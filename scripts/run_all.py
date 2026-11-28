"""Run the full pipeline 00 -> 12. The leakage check runs before every train/eval step."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import assert_no_leakage  # noqa: E402

STEPS = [
    ("00_download_kaggle.py", False), ("01_inspect_dataset.py", False),
    ("02_consolidate_and_convert.py", False), ("03_split.py", False),
    ("04_audit_leakage.py", False), ("05_audit_near_duplicates.py", False),
    ("06_audit_label_purity.py", False),
    ("07_train_stage1.py", True), ("08_train_stage2.py", True), ("make_table2.py", False),
    ("09_evaluate.py", True), ("10_reproduce_leakage_effect.py", True),
    ("11_benchmark_latency.py", True), ("12_make_figures.py", False),
    ("make_summary.py", False),
]
TRAIN = {"07_train_stage1.py", "08_train_stage2.py"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true", help="only evaluate existing weights")
    ap.add_argument("--from", dest="start", default="00", help="start at step prefix, e.g. 05")
    ap.add_argument("--workers", default=None)
    a = ap.parse_args()
    for script, needs_clean in STEPS:
        if script[:2] < a.start and script[:2].isdigit():
            continue
        if a.skip_train and script in TRAIN:
            print(f"[skip] {script}")
            continue
        if needs_clean:
            assert_no_leakage(hashes=True)
        cmd = [sys.executable, str(HERE / script)]
        if a.workers and script in TRAIN:
            cmd += ["--workers", a.workers]
        print(f"\n######## {script} ########")
        r = subprocess.run(cmd, cwd=HERE.parent)
        if r.returncode != 0:
            print(f"[run_all] {script} failed with code {r.returncode}; stopping.")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
