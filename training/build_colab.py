"""Build datasets/raw from the checked labels and pack it for Google Colab.

  python -m training.build_colab

Reads datasets/labelling/labels_dec2026.json (checked boxes for the nine
December 2026 videos), adds those pictures to datasets/raw and writes
training/colab/bag_dataset.zip.
"""
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

RAW, OUT = Path("datasets/raw"), Path("training/colab/bag_dataset.zip")


def blur_unclear(x, item):
    """Blur packed areas whose bags are not labelled one by one."""
    y, m = cv2.GaussianBlur(x, (0, 0), x.shape[0] / 64), np.zeros(x.shape[:2], bool)
    for b in item["I"]:
        a = [max(0, int(t)) for t in b]
        m[a[1]:a[3], a[0]:a[2]] = True
    for kind, b in item["o"]:
        if kind != "T":
            a = [max(0, int(t)) for t in b]
            m[a[1]:a[3], a[0]:a[2]] = False
    x = x.copy()
    x[m] = y[m]
    return x


if __name__ == "__main__":
    caps = {}
    for key, item in json.loads(Path("datasets/labelling/labels_dec2026.json").read_text()).items():
        video, frame = key.split(":")
        cap = caps.setdefault(video, cv2.VideoCapture(f"videos/training/{video}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, x = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read {key}")
        h, w = x.shape[:2]
        lines = []
        for kind, b in item["o"]:
            if video == "cartons" and kind == "T" and b[1] < h * .23:
                continue                      # stock model mistook the shop front for a truck
            x1, x2 = np.clip([b[0], b[2]], 0, w) / w
            y1, y2 = np.clip([b[1], b[3]], 0, h) / h
            if (x2 - x1) * w > 3 and (y2 - y1) * h > 3:
                lines.append(f"{'PBT'.index(kind)} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
        name = f"{video}__{int(frame):07d}"
        cv2.imwrite(str(RAW / "images" / f"{name}.jpg"), blur_unclear(x, item), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (RAW / "labels" / f"{name}.txt").write_text("\n".join(lines))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count, bags = {}, {}
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:
        for img in sorted((RAW / "images").glob("*.jpg")):
            lab = RAW / "labels" / f"{img.stem}.txt"
            if not lab.exists():
                continue
            z.write(img, f"images/{img.name}")
            z.write(lab, f"labels/{lab.name}")
            v = img.stem.split("__")[0]
            count[v] = count.get(v, 0) + 1
            bags[v] = bags.get(v, 0) + sum(t.startswith("1 ") for t in lab.read_text().splitlines())
    for v in count:
        print(f"{v:16}{count[v]:4} pictures {bags[v]:5} bags")
    print("total", sum(count.values()), "pictures", sum(bags.values()), "bags ->", OUT, f"{OUT.stat().st_size/1e6:.0f} MB")
