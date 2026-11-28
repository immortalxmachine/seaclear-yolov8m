# Table 2 - training configuration (configured vs applied)

Under `optimizer=auto`, Ultralytics picks the optimizer, lr0 and momentum itself (SGD when iterations > 10k, otherwise AdamW with lr0 = 0.002*5/(4+nc)), ignoring the configured lr0. `label_smoothing` is not applied by Ultralytics 8.x.

| setting | stage1 configured | stage1 applied | stage1 paper | stage2 configured | stage2 applied | stage2 paper |
|---|---|---|---|---|---|---|
| epochs | 120 | 120 |  | 30 | 30 |  |
| patience | 20 | 20 |  | 20 | 20 |  |
| imgsz | 640 | 640 |  | 640 | 640 |  |
| batch | 8 | 8 |  | 8 | 8 |  |
| optimizer | auto | MuSGD | auto -> SGD-type (MuSGD) | auto | AdamW | auto -> AdamW |
| lr0 | 0.0100 | 0.0100 | ~1e-2 | 0.0005 | 0.0013 | 1.25e-3 -> 1.25e-5 |
| lrf | 0.0100 | 0.0100 |  | 0.0100 | 0.0100 |  |
| momentum | 0.9370 | 0.9000 | 0.9000 | 0.9370 | 0.9000 |  |
| cos_lr | True | True |  | True | True |  |
| weight_decay | 0.0005 | 0.0005 |  | 0.0005 | 0.0005 |  |
| warmup_epochs | 5 | 5 |  | 3 | 3 |  |
| mosaic | 1.0000 | 1.0000 |  | 0.7500 | 0.7500 |  |
| mixup | 0.0500 | 0.0500 |  | 0.1500 | 0.1500 |  |
| close_mosaic | 15 | 15 |  | 10 | 10 |  |
| hsv_h | 0.0150 | 0.0150 |  | 0.0150 | 0.0150 |  |
| hsv_s | 0.7000 | 0.7000 |  | 0.5000 | 0.5000 |  |
| hsv_v | 0.4000 | 0.4000 |  | 0.3000 | 0.3000 |  |
| degrees | 5 | 5 |  | 5 | 5 |  |
| shear | 2.0000 | 2.0000 |  | 1.0000 | 1.0000 |  |
| fliplr | 0.5000 | 0.5000 |  | 0.5000 | 0.5000 |  |
| flipud | 0.1000 | 0.1000 |  | 0.1000 | 0.1000 |  |
| label_smoothing |  |  |  | 0.0500 |  |  |
| amp | True | True |  | True | True |  |
| seed | 42 | 42 |  | 42 | 42 |  |
| deterministic | True | True |  | True | True |  |
| epochs run |  | 120 |  |  | 30 |  |
| best epoch |  | 117 |  |  | 30 |  |
| training time |  | 18.59 h | 5.49 h (stop ep 46, best ep 26) |  | 4.47 h |  |
