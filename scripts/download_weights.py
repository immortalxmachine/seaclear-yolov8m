"""Download the trained Stage-1 / Stage-2 checkpoints from Hugging Face into runs/.

    python scripts/download_weights.py            # both stages
    python scripts/download_weights.py --stage 2  # only the served Stage-2 model
"""
import argparse
import shutil

from common import CFG, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["1", "2", "all"], default="all")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    repo = CFG["huggingface"]["repo_id"]
    for s in (["1", "2"] if a.stage == "all" else [a.stage]):
        dst = p("runs") / f"stage{s}" / "weights" / "best.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download(repo, f"stage{s}_best.pt")
        shutil.copy2(src, dst)
        print(f"stage{s}: {repo}/stage{s}_best.pt -> {dst.relative_to(p('runs').parent)}")


if __name__ == "__main__":
    main()
