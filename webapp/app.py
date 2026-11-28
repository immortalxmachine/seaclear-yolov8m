"""SeaClear underwater-debris detector: Flask web app + JSON API (Stage-2 YOLOv8m).

Run:  python webapp/app.py   ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import math
import random
import time

from flask import (Flask, Response, abort, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)

import core

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
STARTED = time.time()


def fparam(name, default, lo, hi):
    try:
        return min(hi, max(lo, float(request.values.get(name, default))))
    except (TypeError, ValueError):
        return default


def groups_param():
    g = [x for x in request.values.getlist("groups") if x in core.GROUPS]
    return g or list(core.GROUPS)


@app.context_processor
def inject():
    return {"GROUPS": core.GROUPS, "HEX": core.HEX, "GROUP_NOTE": core.GROUP_NOTE,
            "DEVICE_NAME": core.DEVICE_NAME, "DEFAULT_CONF": core.DEFAULT_CONF,
            "DEFAULT_IOU": core.DEFAULT_IOU}


@app.template_filter("tojson_safe")
def tojson_safe(v):
    from markupsafe import Markup
    s = json.dumps(v).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return Markup(s)


# ---------------------------------------------------------------- pages
@app.route("/")
def detect_page():
    s = core.stats()
    return render_template("detect.html", page="detect", recent=s["recent"][:4])


@app.post("/detect")
def detect_post():
    files = [f for f in request.files.getlist("files") if f and f.filename]
    if not files:
        return redirect(url_for("detect_page"))
    bid = core.process_batch(files, fparam("conf", core.DEFAULT_CONF, 0.01, 0.99),
                             fparam("iou", core.DEFAULT_IOU, 0.1, 0.95), groups_param(),
                             int(fparam("frames", 8, 1, 32)))
    if not bid:
        return render_template("detect.html", page="detect", recent=[],
                               error="None of the files could be read as an image or video.")
    return redirect(url_for("batch_page", bid=bid))


@app.route("/batch/<bid>")
def batch_page(bid):
    con = core.db()
    b = con.execute("SELECT * FROM batches WHERE id=?", (bid,)).fetchone()
    if not b:
        abort(404)
    rows = [core.upload_dict(r) for r in con.execute("SELECT * FROM uploads WHERE batch_id=? ORDER BY id", (bid,))]
    con.close()
    totals = {g: sum(r[g] for r in rows) for g in core.GROUPS}
    return render_template("batch.html", page="detect", batch=dict(b), rows=rows, totals=totals,
                           n_det=sum(totals.values()),
                           avg_ms=sum(r["wall_ms"] for r in rows) / max(1, len(rows)))


@app.route("/upload/<int:uid>")
def detail_page(uid):
    up, dets = core.get_upload(uid)
    if not up:
        abort(404)
    con = core.db()
    nav = {k: (con.execute(q, (uid,)).fetchone() or [None])[0] for k, q in (
        ("prev", "SELECT id FROM uploads WHERE id<? ORDER BY id DESC LIMIT 1"),
        ("next", "SELECT id FROM uploads WHERE id>? ORDER BY id LIMIT 1"))}
    con.close()
    return render_template("detail.html", page="history", up=up, dets=dets, nav=nav)


@app.post("/upload/<int:uid>/delete")
def delete(uid):
    core.delete_upload(uid)
    return redirect(request.form.get("next") or url_for("history_page"))


@app.post("/upload/<int:uid>/note")
def save_note(uid):
    con = core.db()
    con.execute("UPDATE uploads SET note=? WHERE id=?", (request.form.get("note", "")[:500], uid))
    con.commit()
    con.close()
    return redirect(url_for("detail_page", uid=uid))


@app.route("/upload/<int:uid>/detections.<fmt>")
def detections_export(uid, fmt):
    up, dets = core.get_upload(uid)
    if not up:
        abort(404)
    if fmt == "csv":
        return Response(core.detections_csv(dets), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=detections_{uid}.csv"})
    if fmt == "json":
        return Response(json.dumps({"upload": up, "detections": dets}, indent=2), mimetype="application/json",
                        headers={"Content-Disposition": f"attachment; filename=detections_{uid}.json"})
    abort(404)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", page="dashboard", s=core.stats())


@app.route("/history")
def history_page():
    q, group, source = request.args.get("q", ""), request.args.get("group", ""), request.args.get("source", "")
    page = max(1, int(request.args.get("page", 1) or 1))
    rows, n = core.history(q, group, source, page)
    return render_template("history.html", page="history", rows=rows, n=n, q=q, group=group,
                           source=source, pg=page, pages=max(1, math.ceil(n / 20)))


@app.route("/history.csv")
def history_csv():
    rows, _ = core.history(request.args.get("q", ""), request.args.get("group", ""),
                           request.args.get("source", ""), 1, 10 ** 9)
    return Response(core.export_csv(rows), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=detection_history.csv"})


@app.post("/history/clear")
def clear_history():
    rows, _ = core.history(per=10 ** 9)
    for r in rows:
        core.delete_upload(r["id"])
    return redirect(url_for("history_page"))


@app.route("/samples")
def samples_page():
    site = request.args.get("site", "")
    sites = ["Bistrina", "Jakljan", "Lokrum", "Marseille", "Slano"]
    result = None
    if request.args.get("run"):
        pool = core.val_images(site if site in sites else "")
        name = request.args.get("name")
        path = next((p for p in pool if p.stem == name), None) if name else None
        path = path or random.choice(pool)
        result = core.run_sample(path, fparam("conf", core.DEFAULT_CONF, 0.01, 0.99),
                                 fparam("iou", core.DEFAULT_IOU, 0.1, 0.95))
    return render_template("samples.html", page="samples", sites=sites, site=site, r=result,
                           conf=fparam("conf", core.DEFAULT_CONF, 0.01, 0.99),
                           iou=fparam("iou", core.DEFAULT_IOU, 0.1, 0.95))


@app.route("/model")
def model_page():
    return render_template("model.html", page="model", m=core.model_card())


@app.route("/api")
def api_page():
    return render_template("api.html", page="api")


@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", page="", code=404, msg="That page or upload doesn't exist."), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("error.html", page="", code=413, msg="Upload is larger than the 500 MB limit."), 413


# ---------------------------------------------------------------- media
@app.route("/media/<kind>/<path:name>")
def media(kind, name):
    if kind not in ("originals", "annotated", "thumbs", "samples"):
        abort(404)
    return send_from_directory(core.STORE / kind, name)


@app.route("/figures/<path:name>")
def figures(name):
    return send_from_directory(core.REPORTS / "figures", name)


# ---------------------------------------------------------------- JSON API
@app.get("/api/health")
def api_health():
    return jsonify(status="ok", device=core.DEVICE_NAME, weights=str(core.WEIGHTS.name),
                   uptime_s=round(time.time() - STARTED), groups=core.GROUPS)


@app.post("/api/predict")
def api_predict():
    files = [f for f in request.files.getlist("files") or request.files.getlist("file") if f and f.filename]
    if not files:
        return jsonify(error="send one or more files as multipart field 'files'"), 400
    conf, iou = fparam("conf", core.DEFAULT_CONF, 0.01, 0.99), fparam("iou", core.DEFAULT_IOU, 0.1, 0.95)
    groups, save = groups_param(), request.values.get("save", "1") != "0"
    if save:
        bid = core.process_batch(files, conf, iou, groups, int(fparam("frames", 8, 1, 32)))
        con = core.db()
        ids = [r[0] for r in con.execute("SELECT id FROM uploads WHERE batch_id=? ORDER BY id", (bid,))]
        con.close()
        out = []
        for i in ids:
            up, dets = core.get_upload(i)
            out.append({"id": i, "filename": up["filename"], "counts": up["counts"], "wall_ms": up["wall_ms"],
                        "detections": [{k: d[k] for k in ("grp", "conf", "x1", "y1", "x2", "y2")} for d in dets],
                        "url": url_for("detail_page", uid=i, _external=True)})
        return jsonify(batch=bid, conf=conf, iou=iou, results=out)
    out = []
    for f in files:
        for name, _, _, img in core.decode_upload(f.read(), f.filename, int(fparam("frames", 8, 1, 32))):
            dets, t = core.infer(img, conf, iou, groups)
            out.append({"filename": name, "timing_ms": t, "detections": dets,
                        "counts": {g: sum(d["group"] == g for d in dets) for g in core.GROUPS}})
    return jsonify(conf=conf, iou=iou, results=out)


@app.get("/api/uploads")
def api_uploads():
    rows, n = core.history(request.args.get("q", ""), request.args.get("group", ""),
                           request.args.get("source", ""), int(request.args.get("page", 1)),
                           min(200, int(request.args.get("per", 50))))
    return jsonify(total=n, uploads=rows)


@app.get("/api/uploads/<int:uid>")
def api_upload(uid):
    up, dets = core.get_upload(uid)
    return (jsonify(upload=up, detections=dets) if up else (jsonify(error="not found"), 404))


@app.get("/api/stats")
def api_stats():
    s = core.stats()
    s.pop("recent", None)
    return jsonify(s)


if __name__ == "__main__":
    if not core.WEIGHTS.exists():
        raise SystemExit(f"Missing {core.WEIGHTS}. Fetch it with:  python scripts/download_weights.py --stage 2")
    core.db().close()
    core.model()  # load once at startup
    print(f" * model loaded on {core.DEVICE_NAME}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)
