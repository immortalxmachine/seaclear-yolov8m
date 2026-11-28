"""Backend core for the SeaClear web app: model, inference, drawing, storage, SQLite."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = ROOT / "runs" / "stage2" / "weights" / "best.pt"
DB = HERE / "detections.db"
STORE = HERE / "storage"
REPORTS = ROOT / "reports"
VAL_IMAGES = ROOT / "data" / "yolo" / "images" / "val"
VAL_LABELS = ROOT / "data" / "yolo" / "labels" / "val"

GROUPS = ["plastic", "metal", "foam", "other"]
# Validated categorical palette (dark surface #152634): blue, orange, aqua, yellow.
HEX = {"plastic": "#3987e5", "metal": "#d95926", "foam": "#199e70", "other": "#c98500"}
GROUP_NOTE = {
    "plastic": "11 *_plastic categories plus bottle_glass, rope_fiber, cup_ceramic and snack_wrapper_paper (53% not plastic)",
    "metal": "can, wreckage, cable, container (all genuinely metal)",
    "foam": "animal_sponge only: a living organism, not foam litter",
    "other": "fauna, vegetation, ROV parts and unmatched litter (tyres, cement tubes, bricks…)",
}
DEFAULT_CONF, DEFAULT_IOU = 0.25, 0.45
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def bgr(hexcol: str):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


# ---------------------------------------------------------------- model
DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        _MODEL = YOLO(str(WEIGHTS))
        _MODEL.predict(np.zeros((640, 640, 3), np.uint8), device=DEVICE, verbose=False)  # warm-up
    return _MODEL


def infer(img_bgr: np.ndarray, conf: float, iou: float, groups: list[str]):
    """Run Stage-2 YOLOv8m. Returns (detections, timing dict)."""
    t0 = time.perf_counter()
    r = model().predict(img_bgr, imgsz=640, conf=conf, iou=iou, device=DEVICE, verbose=False,
                        classes=[GROUPS.index(g) for g in groups] or None)[0]
    wall = (time.perf_counter() - t0) * 1000
    dets = []
    for box, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                         r.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = (float(v) for v in box)
        dets.append({"group": GROUPS[c], "conf": float(s), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    dets.sort(key=lambda d: -d["conf"])
    sp = r.speed
    return dets, {"pre": sp["preprocess"], "infer": sp["inference"], "post": sp["postprocess"], "wall": wall}


def draw(img_bgr: np.ndarray, dets: list[dict], gt: list[dict] | None = None) -> np.ndarray:
    out = img_bgr.copy()
    H, W = out.shape[:2]
    th = max(2, round(W / 640))
    fs = max(0.5, W / 2400)
    for g in gt or []:
        x1, y1, x2, y2 = map(int, (g["x1"], g["y1"], g["x2"], g["y2"]))
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), th, cv2.LINE_AA)
    for d in dets:
        col = bgr(HEX[d["group"]])
        x1, y1, x2, y2 = map(int, (d["x1"], d["y1"], d["x2"], d["y2"]))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1, cv2.LINE_AA)
        label = d.get("label") or f"{d['group']} {d['conf']:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = y1 - 6 if y1 - tht - 10 > 0 else y1 + tht + 10
        cv2.rectangle(out, (x1, ty - tht - 6), (x1 + tw + 8, ty + 4), col, -1)
        cv2.putText(out, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 15, 15), th, cv2.LINE_AA)
    return out


def thumb(img: np.ndarray, w=360) -> np.ndarray:
    h = int(img.shape[0] * w / img.shape[1])
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- storage
def save_img(kind: str, name: str, img: np.ndarray, quality=88) -> str:
    d = STORE / kind
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return name


def decode_upload(data: bytes, filename: str, n_frames: int):
    """Yield (display_name, source_type, frame_index, image) for an image or a video."""
    suffix = Path(filename).suffix.lower()
    if suffix in VIDEO_EXT:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(data)
            path = f.name
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        for i in np.linspace(0, total - 1, min(n_frames, total)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                yield f"{filename} @ {i / fps:.1f}s (frame {i})", "video", int(i), fr
        cap.release()
        Path(path).unlink(missing_ok=True)
    elif suffix in IMAGE_EXT:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            yield filename, "image", None, img


# ---------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
  id TEXT PRIMARY KEY, created TEXT, conf REAL, iou REAL, groups TEXT, n_items INT);
CREATE TABLE IF NOT EXISTS uploads (
  id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, timestamp TEXT, filename TEXT,
  source_type TEXT, frame_index INT, width INT, height INT, conf REAL, iou REAL,
  pre_ms REAL, infer_ms REAL, post_ms REAL, wall_ms REAL, n_det INT,
  plastic INT, metal INT, foam INT, other INT,
  orig_file TEXT, annot_file TEXT, thumb_file TEXT, note TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, upload_id INT, grp TEXT, conf REAL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL);
CREATE INDEX IF NOT EXISTS ix_det_upload ON detections(upload_id);
CREATE INDEX IF NOT EXISTS ix_up_batch ON uploads(batch_id);
"""


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    cols = [r[1] for r in con.execute("PRAGMA table_info(uploads)")]
    if cols and "batch_id" not in cols:  # pre-redesign schema -> keep it, out of the way
        con.execute("ALTER TABLE uploads RENAME TO uploads_legacy")
    con.executescript(SCHEMA)
    return con


def process_batch(files, conf: float, iou: float, groups: list[str], n_frames: int) -> str:
    bid = uuid.uuid4().hex[:10]
    con = db()
    n = 0
    for f in files:
        data = f.read()
        for name, stype, fidx, img in decode_upload(data, f.filename, n_frames):
            dets, t = infer(img, conf, iou, groups)
            stem = f"{bid}_{n:03d}.jpg"
            save_img("originals", stem, img, 92)
            annot = draw(img, dets)
            save_img("annotated", stem, annot)
            save_img("thumbs", stem, thumb(annot))
            counts = {g: sum(d["group"] == g for d in dets) for g in GROUPS}
            cur = con.execute(
                "INSERT INTO uploads (batch_id, timestamp, filename, source_type, frame_index, width, height,"
                " conf, iou, pre_ms, infer_ms, post_ms, wall_ms, n_det, plastic, metal, foam, other,"
                " orig_file, annot_file, thumb_file) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bid, datetime.now().isoformat(timespec="seconds"), name, stype, fidx, img.shape[1],
                 img.shape[0], conf, iou, t["pre"], t["infer"], t["post"], t["wall"], len(dets),
                 *[counts[g] for g in GROUPS], stem, stem, stem))
            con.executemany("INSERT INTO detections (upload_id, grp, conf, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?)",
                            [(cur.lastrowid, d["group"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"])
                             for d in dets])
            n += 1
    con.execute("INSERT INTO batches VALUES (?,?,?,?,?,?)",
                (bid, datetime.now().isoformat(timespec="seconds"), conf, iou, ",".join(groups), n))
    con.commit()
    con.close()
    return bid if n else ""


def upload_dict(row) -> dict:
    d = dict(row)
    d["counts"] = {g: d[g] for g in GROUPS}
    return d


def get_upload(uid: int):
    con = db()
    row = con.execute("SELECT * FROM uploads WHERE id=?", (uid,)).fetchone()
    if not row:
        return None, []
    dets = [dict(r) for r in con.execute("SELECT * FROM detections WHERE upload_id=? ORDER BY conf DESC", (uid,))]
    con.close()
    return upload_dict(row), dets


def delete_upload(uid: int):
    con = db()
    row = con.execute("SELECT * FROM uploads WHERE id=?", (uid,)).fetchone()
    if row:
        for kind, col in (("originals", "orig_file"), ("annotated", "annot_file"), ("thumbs", "thumb_file")):
            (STORE / kind / row[col]).unlink(missing_ok=True)
        con.execute("DELETE FROM detections WHERE upload_id=?", (uid,))
        con.execute("DELETE FROM uploads WHERE id=?", (uid,))
        con.commit()
    con.close()


def stats() -> dict:
    con = db()
    tot = con.execute("SELECT COUNT(*) n, COALESCE(SUM(n_det),0) det, COALESCE(AVG(wall_ms),0) ms,"
                      " COUNT(DISTINCT batch_id) batches, COALESCE(SUM(plastic),0) plastic,"
                      " COALESCE(SUM(metal),0) metal, COALESCE(SUM(foam),0) foam,"
                      " COALESCE(SUM(other),0) other, COALESCE(AVG(infer_ms),0) infer FROM uploads").fetchone()
    per_day = [dict(r) for r in con.execute(
        "SELECT substr(timestamp,1,10) day, COUNT(*) images, SUM(n_det) det FROM uploads "
        "GROUP BY day ORDER BY day")]
    confs = con.execute("SELECT grp, conf FROM detections").fetchall()
    bins = [round(0.05 * i, 2) for i in range(20)]
    hist = {g: [0] * 20 for g in GROUPS}
    for r in confs:
        hist[r["grp"]][min(19, int(r["conf"] / 0.05))] += 1
    sizes = con.execute("SELECT grp, (x2-x1)*(y2-y1) a FROM detections").fetchall()
    size_bins = ["<0.1%", "0.1–0.5%", "0.5–1%", "1–2%", "2–5%", ">5%"]
    edges = [0.001, 0.005, 0.01, 0.02, 0.05]
    size_hist = {g: [0] * 6 for g in GROUPS}
    for r in sizes:
        frac = r["a"] / (1920 * 1080)
        size_hist[r["grp"]][sum(frac >= e for e in edges)] += 1
    recent = [upload_dict(r) for r in con.execute("SELECT * FROM uploads ORDER BY id DESC LIMIT 8")]
    con.close()
    t = dict(tot)
    return {"total": t, "per_day": per_day, "conf_bins": bins, "conf_hist": hist,
            "size_bins": size_bins, "size_hist": size_hist, "recent": recent,
            "group_totals": {g: t[g] for g in GROUPS}}


def history(q="", group="", source="", page=1, per=20):
    con = db()
    where, args = [], []
    if q:
        where.append("filename LIKE ?")
        args.append(f"%{q}%")
    if group in GROUPS:
        where.append(f"{group} > 0")
    if source in ("image", "video", "sample"):
        where.append("source_type = ?")
        args.append(source)
    w = ("WHERE " + " AND ".join(where)) if where else ""
    n = con.execute(f"SELECT COUNT(*) FROM uploads {w}", args).fetchone()[0]
    rows = [upload_dict(r) for r in con.execute(
        f"SELECT * FROM uploads {w} ORDER BY id DESC LIMIT ? OFFSET ?", args + [per, (page - 1) * per])]
    con.close()
    return rows, n


def export_csv(rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "timestamp", "filename", "source_type", "width", "height", "conf", "iou",
                "wall_ms", "n_det", *GROUPS])
    for r in rows:
        w.writerow([r["id"], r["timestamp"], r["filename"], r["source_type"], r["width"], r["height"],
                    r["conf"], r["iou"], round(r["wall_ms"], 2), r["n_det"], *[r[g] for g in GROUPS]])
    return buf.getvalue()


def detections_csv(dets) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["group", "conf", "x1", "y1", "x2", "y2", "width_px", "height_px"])
    for d in dets:
        w.writerow([d["grp"], round(d["conf"], 4), *[round(d[k], 1) for k in ("x1", "y1", "x2", "y2")],
                    round(d["x2"] - d["x1"], 1), round(d["y2"] - d["y1"], 1)])
    return buf.getvalue()


# ---------------------------------------------------------------- validation samples (ground truth)
def val_images(site: str = ""):
    ims = sorted(VAL_IMAGES.glob("*.jpg"))
    return [p for p in ims if p.name.startswith(site + "__")] if site else ims


def ground_truth(stem: str, W: int, H: int) -> list[dict]:
    f = VAL_LABELS / f"{stem}.txt"
    out = []
    if f.exists():
        for line in f.read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                out.append({"group": GROUPS[int(c)], "x1": (cx - w / 2) * W, "y1": (cy - h / 2) * H,
                            "x2": (cx + w / 2) * W, "y2": (cy + h / 2) * H})
    return out


def box_iou(a, b) -> float:
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def match(dets, gt, thr=0.5):
    """Greedy same-group matching at IoU >= thr. Marks each det tp/fp and each gt matched/missed."""
    used = set()
    for d in dets:
        best, bi = 0.0, -1
        for i, g in enumerate(gt):
            if i in used or g["group"] != d["group"]:
                continue
            v = box_iou(d, g)
            if v > best:
                best, bi = v, i
        d["tp"] = best >= thr
        d["iou"] = round(best, 3)
        if d["tp"]:
            used.add(bi)
    for i, g in enumerate(gt):
        g["matched"] = i in used
    per = {}
    for grp in GROUPS:
        tp = sum(d["tp"] for d in dets if d["group"] == grp)
        fp = sum(not d["tp"] for d in dets if d["group"] == grp)
        fn = sum(not g["matched"] for g in gt if g["group"] == grp)
        per[grp] = {"tp": tp, "fp": fp, "fn": fn, "gt": tp + fn}
    return per


def run_sample(path: Path, conf: float, iou: float):
    img = cv2.imread(str(path))
    H, W = img.shape[:2]
    dets, t = infer(img, conf, iou, GROUPS)
    gt = ground_truth(path.stem, W, H)
    per = match(dets, gt)
    sid = uuid.uuid4().hex[:8]
    save_img("samples", f"{sid}_pred.jpg", draw(img, dets))
    save_img("samples", f"{sid}_gt.jpg", draw(img, [{**g, "conf": 1.0, "label": f"GT {g['group']}"} for g in gt]))
    return {"id": sid, "name": path.stem, "site": path.stem.split("__")[0], "W": W, "H": H,
            "dets": dets, "gt": gt, "per": per, "timing": t}


# ---------------------------------------------------------------- model card data
def read_csv(name: str) -> list[dict]:
    f = REPORTS / name
    if not f.exists():
        return []
    with open(f, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def model_card() -> dict:
    ev = json.loads((REPORTS / "eval_summary.json").read_text()) if (REPORTS / "eval_summary.json").exists() else {}
    meta = {}
    for s in ("stage1", "stage2"):
        f = REPORTS / f"{s}_meta.json"
        meta[s] = json.loads(f.read_text()) if f.exists() else {}
    return {
        "eval": ev, "meta": meta,
        "table1": read_csv("table1_label_space.csv"),
        "table3": read_csv("table3_leakage_effect.csv"),
        "table4": read_csv("table4_stage_comparison.csv"),
        "table5": read_csv("table5_per_group.csv"),
        "latency": read_csv("latency.csv"),
        "split": read_csv("split_site_counts.csv"),
        "near_dup": read_csv("near_duplicates_by_site.csv"),
        "figures": sorted(p.name for p in (REPORTS / "figures").glob("*.png")),
    }
