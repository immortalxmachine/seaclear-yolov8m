# Leakage audit

- train images: 6888
- val images: 1722
- filename overlap: 0
- MD5 overlap: 0

The original prep script used `os.makedirs(..., exist_ok=True)` without clearing output folders, so repeated runs left 500 images in both train and val (val had 2,222 instead of 1,722). `03_split.py` now `rmtree`s the output folders every run, and `run_all.py` calls this check before every training and evaluation step.
