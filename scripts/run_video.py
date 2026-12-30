"""Run the engine on one video from the terminal (no database or browser).

  python scripts/run_video.py videos/x.mp4 --line 0.5,0,0.5,1 --out out.mp4
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2

from config.loader import load_settings
from counting.engine import Engine
from detection.sources import open_source

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--line", help="x1,y1,x2,y2 as fractions; side A is left of the direction of travel")
ap.add_argument("--flip", action="store_true")
ap.add_argument("--layout", help="JSON file with a line or zones layout")
ap.add_argument("--mode", choices=["loading", "unloading", "bidirectional"])
ap.add_argument("--backend", choices=["auto", "custom", "openvocab", "coco"])
ap.add_argument("--imgsz", type=int)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--frames", type=int, default=0, help="stop after N frames")
ap.add_argument("--out", help="write an annotated mp4")
ap.add_argument("--events", help="write events as JSON")
a = ap.parse_args()

cfg = load_settings()
if a.mode: cfg["counting"]["mode"] = a.mode
if a.backend: cfg["detector"]["backend"] = a.backend
if a.imgsz: cfg["detector"]["imgsz"] = a.imgsz
if a.layout:
    layout = json.loads(Path(a.layout).read_text())
else:
    v = list(map(float, (a.line or "0.5,0,0.5,1").split(",")))
    layout = {"type": "line", "line": [v[:2], v[2:]], "flip": a.flip}

src = open_source("file", a.video, cfg["video"], a.start)
engine = writer = None
events, n, ms, seen = [], 0, 0.0, {"bag": 0, "person": 0, "truck": 0}
t0 = time.time()
while (item := src.read()) and not (a.frames and n >= a.frames):
    frame, idx, t = item
    if engine is None:
        engine = Engine(cfg, layout, (frame.shape[1], frame.shape[0]), src.fps / cfg["video"]["file_stride"])
        t0 = time.time()
    res = engine.process(frame, idx, t)
    n += 1
    ms += res.infer_ms
    seen["bag"] += len(res.bags); seen["person"] += len(res.persons); seen["truck"] += len(res.trucks)
    events += res.events
    for e in res.events:
        print(f"{t:7.2f}s bag {e.bag_id} {e.direction} {e.status} {','.join(e.reasons)}")
    if a.out:
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (frame.shape[1], frame.shape[0]))
        writer.write(engine.draw(frame, res))
if writer: writer.release()
src.close()
if a.events: Path(a.events).write_text(json.dumps([asdict(e) for e in events], indent=1))
if engine is None: sys.exit("No frames could be read")
ok = lambda d: sum(e.direction == d and e.status == "confirmed" for e in events)
print(json.dumps({"backend": engine.detector.backend, "device": engine.detector.device, "frames": n,
                  "fps_total": round(n / (time.time() - t0), 1), "engine_ms": round(ms / n, 1),
                  "avg_per_frame": {k: round(v / n, 2) for k, v in seen.items()},
                  "loading": ok("loading"), "unloading": ok("unloading"),
                  "pending_review": sum(e.status == "pending" for e in events)}))
