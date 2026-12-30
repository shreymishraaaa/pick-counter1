"""Download a public Roboflow dataset and rename its classes to ours.

  export ROBOFLOW_API_KEY=...      (free account; roboflow.com > Settings > API)
  python -m training.import_roboflow image-nizck/bag-count-dkqaz --version 1 --map bag=bag,person=person,truck=truck

Check the dataset's licence on its page first. Pictures go to
datasets/raw as their own group per original file name.
"""
import argparse
import io
import json
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import yaml

OURS = {"person": 0, "bag": 1, "truck": 2}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-importer/1.0"}), timeout=120) as r:
        return r.read()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project", help="workspace/project")
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--map", required=True, help="theirs=ours,...  classes not listed are dropped")
    ap.add_argument("--raw", type=Path, default=Path("datasets/raw"))
    a = ap.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY") or exit("Set ROBOFLOW_API_KEY first")
    table = {k.strip().lower(): OURS[v.strip()] for k, v in (x.split("=") for x in a.map.split(","))}
    info = json.loads(get(f"https://api.roboflow.com/{a.project}/{a.version}/yolov8?api_key={urllib.parse.quote(key)}"))
    if "export" not in info:
        raise SystemExit(f"Roboflow has no ready YOLO export: {info.get('message', info)}")
    slug = re.sub(r"\W+", "-", a.project)
    for k in ("images", "labels"):
        (a.raw / k).mkdir(parents=True, exist_ok=True)
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(io.BytesIO(get(info["export"]["link"]))).extractall(tmp)
        names = yaml.safe_load((Path(tmp) / "data.yaml").read_text())["names"]
        names = names if isinstance(names, list) else [names[i] for i in sorted(names)]
        print("their classes:", names)
        for img in Path(tmp).glob("*/images/*"):
            lab = img.parent.parent / "labels" / f"{img.stem}.txt"
            lines = []
            for line in lab.read_text().splitlines() if lab.exists() else []:
                v = line.split()
                c = table.get(names[int(v[0])].lower())
                if c is None:
                    continue
                f = list(map(float, v[1:]))
                if len(f) > 4:                      # polygon -> box
                    xs, ys = f[::2], f[1::2]
                    f = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)]
                lines.append(f"{c} " + " ".join(f"{x:.6f}" for x in f))
            # "clip7-0012_jpg.rf.<hash>" -> group "clip7": augmented copies and
            # numbered frames of one recording must stay together.
            base = re.sub(r"_(jpe?g|png)\.rf\..*$", "", img.stem)
            group = re.sub(r"[-_ ]*\d+$", "", base) or "numbered"
            name = f"{slug}-{re.sub(r'[^A-Za-z0-9-]+', '-', group)}__{img.stem}"
            shutil.copy2(img, a.raw / "images" / f"{name}{img.suffix}")
            (a.raw / "labels" / f"{name}.txt").write_text("\n".join(lines))
            n += 1
    print(n, "pictures imported. Look through the labels before training: public labels vary in quality.")
