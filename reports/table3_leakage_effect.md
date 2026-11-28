# Table 3 - effect of train/val leakage (Stage 2, validation estimates)

The contaminated set = the 1,722 clean val images + 500 images sampled (seed 42) from train. This *simulates* the original `exist_ok=True` bug; it does not recreate the exact 500 images the bug duplicated. Delta = clean - contaminated.

| metric | contaminated (2,222) | clean (1,722) | delta | paper contaminated | paper clean | paper delta |
|---|---|---|---|---|---|---|
| P | 0.9345 | 0.9225 | -0.0120 | 0.9386 | 0.9301 | -0.0085 |
| R | 0.9190 | 0.9022 | -0.0167 | 0.9033 | 0.8839 | -0.0194 |
| mAP50 | 0.9606 | 0.9503 | -0.0104 | 0.9502 | 0.9379 | -0.0123 |
| mAP50_95 | 0.7505 | 0.7277 | -0.0228 | 0.7336 | 0.7067 | -0.0269 |
