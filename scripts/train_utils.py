"""Helpers shared by stage-1 / stage-2 training: log capture and applied-args reporting."""
from __future__ import annotations

import io
import logging
import re
import sys
import time
from pathlib import Path

import yaml

from common import CFG, ROOT, p


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def capture_logs(logfile: Path):
    """Mirror stdout/stderr and the Ultralytics logger into logfile."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    fh = open(logfile, "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, fh)
    sys.stderr = Tee(sys.__stderr__, fh)
    handler = logging.StreamHandler(fh)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger("ultralytics").addHandler(handler)
    return fh


OPT_RE = re.compile(r"optimizer:\s*(?:'optimizer=auto'.*?determining best 'optimizer', 'lr0' and "
                    r"'momentum' automatically\.\.\.\s*)?.*?optimizer:\s*(\w+)\(lr=([\d.eE+-]+),\s*"
                    r"momentum=([\d.eE+-]+)", re.S)
SIMPLE_RE = re.compile(r"(\w+)\(lr=([\d.eE+-]+),\s*momentum=([\d.eE+-]+)\)")


def parse_optimizer(logtext: str) -> dict | None:
    m = SIMPLE_RE.findall(logtext)
    if not m:
        return None
    name, lr, mom = m[-1]
    return {"optimizer": name, "lr0": float(lr), "momentum": float(mom),
            "auto": "optimizer=auto" in logtext}


def acquire_lock(name: str):
    """Refuse to start if another training process holds runs/<name>.lock (stale locks are cleared)."""
    import atexit
    import os
    lock = p("runs") / f"{name}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        pid = int(lock.read_text().strip() or 0)
        try:
            import psutil
            alive = psutil.pid_exists(pid)
        except ImportError:
            alive = True
        if alive:
            print(f"[lock] {name} already running (pid {pid}); refusing to start a second copy.")
            sys.exit(3)
    lock.write_text(str(os.getpid()))
    atexit.register(lambda: lock.unlink(missing_ok=True))


def pick_workers() -> int:
    return CFG["train"]["workers"]


def run_dir(name: str) -> Path:
    return p("runs") / name


def applied_args(name: str) -> dict:
    f = run_dir(name) / "args.yaml"
    return yaml.safe_load(open(f, encoding="utf-8")) if f.exists() else {}


def fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.2f} h"


def timed(fn):
    t0 = time.time()
    out = fn()
    return out, time.time() - t0
