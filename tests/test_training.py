import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from config.loader import ROOT
from training.evaluate_counting import match
from training.split_dataset import split_groups


def test_split_keeps_videos_whole_and_fills_every_split():
    plan = split_groups({f"v{i}": 10 + i for i in range(10)})
    assert set(plan.values()) == {"train", "val", "test"} and len(plan) == 10
    assert set(split_groups({"a": 900, "b": 5, "c": 5}).values()) == {"train", "val", "test"}
    with pytest.raises(SystemExit):
        split_groups({"a": 1, "b": 1})


def test_split_script(tmp_path):
    raw = tmp_path / "raw"
    for d in ("images", "labels"):
        (raw / d).mkdir(parents=True)
    for v in "abcd":
        for i in range(5):
            cv2.imwrite(str(raw / "images" / f"{v}__{i}.jpg"), np.zeros((32, 32, 3), np.uint8))
            (raw / "labels" / f"{v}__{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "bags"
    r = subprocess.run([sys.executable, "-m", "training.split_dataset", "--raw", str(raw), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    seen = {}
    for p in (out / "images").glob("*/*.jpg"):
        seen.setdefault(p.name.split("__")[0], set()).add(p.parent.name)
    assert len(seen) == 4 and all(len(s) == 1 for s in seen.values())


def test_count_matching():
    u = lambda *ts: [{"t": t, "direction": "unloading"} for t in ts]
    r = match(u(1, 5, 9), u(1.2, 1.4, 5.1, 20), 1.0)
    assert (r["matched"], r["missed"], r["duplicates"], r["false"]) == (2, 1, 1, 1)
