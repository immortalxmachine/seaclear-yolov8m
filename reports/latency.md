# Latency (Stage 2, batch 1, NVIDIA GeForce RTX 4060 Laptop GPU)

20 warm-up + 500 timed val images per precision, letterbox 640, conf 0.25, NMS IoU 0.45. Pre-process includes decoding and letterboxing a 1920x1080 JPEG. The paper doesn't state its precision; it used an RTX 3050 Laptop (4 GB), so timings aren't directly comparable. Laptop GPU clocks also depend on the power mode.

| metric | ours FP32 | ours FP16 | paper |
|---|---|---|---|
| pre-process (ms) | 3.1300 | 3.1400 | 0.2400 |
| inference (ms) | 20.3300 | 19.9000 | 14.9000 |
| NMS / post (ms) | 3.1000 | 3.0800 | 1.1300 |
| total (ms) | 26.5600 | 26.1300 | 16.2700 |
| FPS | 37.6000 | 38.3000 | 61.5000 |
| params | 25842076.0000 | 25842076.0000 | 25842076 |
| GFLOPs | 78.7000 | 78.7000 | 78.7000 |
| checkpoint (MB) | 52.0000 | 52.0000 | ~50 |
