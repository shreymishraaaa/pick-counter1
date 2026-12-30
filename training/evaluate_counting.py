"""Compare the system's counts with a human count, event by event.

  python -m training.evaluate_counting truth.json

truth.json, written by someone who watched the videos:
[{"video": "videos/a.mp4", "layout": {"type": "line", "line": [[0.5,0],[0.5,1]]},
  "events": [{"t": 12.4, "direction": "unloading"}, ...]}]
"""
import argparse
import json
import time
from pathlib import Path

from config.loader import load_settings
from counting.engine import Engine
from detection.detector import Detector
from detection.sources import open_source


def match(truth, found, tol):
    """Pair each true crossing with the nearest free system event."""
    pairs = sorted((abs(a["t"] - b["t"]), i, j) for i, a in enumerate(truth) for j, b in enumerate(found)
                   if a["direction"] == b["direction"] and abs(a["t"] - b["t"]) <= tol)
    used_i, used_j = set(), set()
    for _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j)
    extra = [b for j, b in enumerate(found) if j not in used_j]
    dup = sum(any(abs(b["t"] - a["t"]) <= tol and a["direction"] == b["direction"] for a in truth) for b in extra)
    return {"true": len(truth), "counted": len(found), "matched": len(used_i), "missed": len(truth) - len(used_i),
            "duplicates": dup, "false": len(extra) - dup}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("truth", type=Path)
    ap.add_argument("--tolerance", type=float, default=2.0, help="seconds")
    ap.add_argument("--imgsz", type=int)
    a = ap.parse_args()
    cfg = load_settings({"detector": {"imgsz": a.imgsz}} if a.imgsz else None)
    det, total = Detector(cfg["detector"]), {}
    for item in json.loads(a.truth.read_text()):
        src, eng, found, pending, n, t0 = open_source("file", item["video"], cfg["video"]), None, [], 0, 0, time.time()
        while f := src.read():
            eng = eng or Engine(cfg, item["layout"], (f[0].shape[1], f[0].shape[0]), src.fps / cfg["video"]["file_stride"], det)
            for e in eng.process(*f).events:
                pending += e.status == "pending"
                if e.status == "confirmed":
                    found.append({"t": e.t, "direction": e.direction})
            n += 1
        r = {**match(item["events"], found, a.tolerance), "pending": pending}
        print(item["video"], r, "fps", round(n / (time.time() - t0), 1))
        for k, v in r.items():
            total[k] = total.get(k, 0) + v
    if total.get("true"):
        total["count_error_pct"] = round(100 * abs(total["counted"] - total["true"]) / total["true"], 2)
    print("TOTAL", json.dumps(total), "backend:", det.backend)
