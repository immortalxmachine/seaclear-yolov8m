"""Phase 4a: exact-filename + MD5 overlap between images/train and images/val (must be 0)."""
from common import Checks, check_leakage, write_report


def main():
    r = check_leakage()
    write_report("leakage_audit.md",
                 "# Leakage audit\n\n"
                 f"- train images: {r['n_train']}\n- val images: {r['n_val']}\n"
                 f"- filename overlap: {len(r['name_overlap'])}\n"
                 f"- MD5 overlap: {len(r['md5_overlap'])}\n\n"
                 "The original prep script used `os.makedirs(..., exist_ok=True)` without clearing "
                 "output folders, so repeated runs left 500 images in both train and val (val had "
                 "2,222 instead of 1,722). `03_split.py` now `rmtree`s the output folders every run, "
                 "and `run_all.py` calls this check before every training and evaluation step.\n"
                 + ("\nOverlapping files:\n" + "\n".join(f"- {x}" for x in r["name_overlap"][:50])
                    if r["name_overlap"] else ""))
    c = Checks("Phase 4a leakage audit")
    c.add("filename overlap == 0", not r["name_overlap"], str(len(r["name_overlap"])))
    c.add("MD5 overlap == 0", not r["md5_overlap"], str(len(r["md5_overlap"])))
    c.summary()


if __name__ == "__main__":
    main()
