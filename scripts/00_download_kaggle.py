"""Phase 0: download the SeaClear Marine Debris dataset from Kaggle into data/raw."""
import subprocess
import sys
from pathlib import Path

from common import CFG, ROOT, Checks, p

KAGGLE = [sys.executable, "-m", "kaggle.cli"]


def kaggle(*args, check=True):
    r = subprocess.run(KAGGLE + list(args), capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout, r.stderr)
    return r


def main():
    home = Path.home() / ".kaggle"
    creds = [home / "kaggle.json", home / "access_token"]
    if not any(c.exists() for c in creds):
        print("No Kaggle credentials found. Create an API token at https://www.kaggle.com/settings "
              f"and save it as {home / 'kaggle.json'} (or {home / 'access_token'}).")
        sys.exit(1)

    raw = p("raw")
    if any(raw.rglob("*.json")) and sum(1 for _ in raw.rglob("*.jpg")) > 0:
        print(f"[skip] data already present in {raw}")
    else:
        slug = CFG["kaggle"]["primary_slug"]
        r = kaggle("datasets", "files", slug, check=False)
        if r.returncode != 0:
            print(f"slug {slug} not found; searching ...")
            r = kaggle("datasets", "list", "-s", CFG["kaggle"]["search_query"])
            print(r.stdout)
            print("Pick the 'Seaclear Marine Debris Detection and Segmentation' slug, set "
                  "kaggle.primary_slug in config.yaml and re-run.")
            print(f"Fallback: 4TU.ResearchData DOI {CFG['kaggle']['fallback_doi']}")
            sys.exit(1)
        print(f"[chosen slug] {slug}")
        print(r.stdout[:2000])
        raw.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(KAGGLE + ["datasets", "download", "-d", slug, "-p", str(raw), "--unzip"])
        if r.returncode != 0:
            print(f"Kaggle download failed. Fallback DOI: {CFG['kaggle']['fallback_doi']}")
            sys.exit(1)

    # verification
    import json
    imgs = [x for x in raw.rglob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    jsons = [x for x in raw.rglob("*.json")]
    n_ann, cats, sizes = 0, set(), set()
    for j in jsons:
        try:
            d = json.load(open(j, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "annotations" not in d:
            continue
        n_ann += len(d["annotations"])
        cats |= {c["name"] for c in d.get("categories", [])}
        sizes |= {(im["width"], im["height"]) for im in d.get("images", [])}
    folders = " ".join(str(x.relative_to(raw)) for x in raw.rglob("*") if x.is_dir()).lower()
    e = CFG["expected"]
    c = Checks("Phase 0 download")
    c.add("images == 8610", len(imgs) == e["images"], str(len(imgs)))
    c.add("annotations == 31555", n_ann == e["annotations"], str(n_ann))
    c.add("categories == 40", len(cats) == e["categories"], str(len(cats)))
    c.add("all images 1920x1080", sizes == {(e["width"], e["height"])}, str(sizes))
    for s in e["sites"]:
        c.add(f"site '{s}' in folder names", s.lower() in folders)
    c.summary()


if __name__ == "__main__":
    main()
