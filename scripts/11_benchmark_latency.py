"""Phase 9: Stage-2 latency benchmark (letterbox 640, conf .25, NMS IoU .45, batch 1, GPU).

Measured twice: FP32 predict() (Ultralytics default) and FP16 (half=True, what AMP validation uses).
"""
import pandas as pd
import torch

from common import CFG, df_to_md, list_images, p, set_seed, write_report

N_WARM, N_TIMED = 20, 500


def bench(model, imgs, dev, half):
    kw = dict(imgsz=640, conf=CFG["infer"]["conf"], iou=CFG["infer"]["iou"], device=dev,
              half=half, verbose=False)
    for im in imgs[:N_WARM]:
        model.predict(str(im), **kw)
    sp = pd.DataFrame([model.predict(str(im), **kw)[0].speed for im in imgs[N_WARM:N_WARM + N_TIMED]])
    pre, inf, post = sp["preprocess"].mean(), sp["inference"].mean(), sp["postprocess"].mean()
    return pre, inf, post, pre + inf + post


def main():
    set_seed()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    w = p("runs") / "stage2" / "weights" / "best.pt"
    model = YOLO(str(w))
    cuda = torch.cuda.is_available()
    dev = 0 if cuda else "cpu"
    imgs = list_images(p("yolo") / "images" / "val")
    assert len(imgs) >= N_WARM + N_TIMED, "not enough val images"
    r32 = bench(model, imgs, dev, half=False)
    r16 = bench(model, imgs, dev, half=True) if cuda else r32

    params, gflops = int(get_num_params(model.model)), float(get_flops(model.model, imgsz=640))
    size_mb = w.stat().st_size / 1e6
    pp = CFG["paper"]["latency_ms"]
    rows = []
    for name, i, ref in (("pre-process (ms)", 0, pp["pre"]), ("inference (ms)", 1, pp["infer"]),
                         ("NMS / post (ms)", 2, pp["nms"]), ("total (ms)", 3, pp["total"])):
        rows.append([name, round(r32[i], 2), round(r16[i], 2), ref])
    rows.append(["FPS", round(1000 / r32[3], 1), round(1000 / r16[3], 1), pp["fps"]])
    rows += [["params", params, params, CFG["paper"]["params"]],
             ["GFLOPs", round(gflops, 1), round(gflops, 1), CFG["paper"]["gflops"]],
             ["checkpoint (MB)", round(size_mb, 1), round(size_mb, 1), "~50"]]
    df = pd.DataFrame(rows, columns=["metric", "ours FP32", "ours FP16", "paper"])
    df.to_csv(p("reports") / "latency.csv", index=False)
    gpu = torch.cuda.get_device_name(0) if cuda else "CPU"
    write_report("latency.md", f"# Latency (Stage 2, batch 1, {gpu})\n\n"
                 f"{N_WARM} warm-up + {N_TIMED} timed val images per precision, letterbox 640, conf "
                 f"{CFG['infer']['conf']}, NMS IoU {CFG['infer']['iou']}. Pre-process includes "
                 "decoding and letterboxing a 1920x1080 JPEG. The paper doesn't state its precision; "
                 "it used an RTX 3050 Laptop (4 GB), so timings aren't directly comparable. Laptop GPU "
                 "clocks also depend on the power mode.\n\n" + df_to_md(df) + "\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
