"""Step 3. Build the YOLO folders and data.yaml, split BY VIDEO.

  python -m training.split_dataset

Neighbouring frames look almost the same. If they landed in both train and
test, the score would look great and mean nothing (data leakage). So all
pictures from one video always go to the same split.
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

NAMES = {0: "person", 1: "bag", 2: "truck"}


def split_groups(sizes: dict[str, int], ratios=(0.7, 0.2, 0.1), seed=0) -> dict[str, str]:
    """Each video goes to the split that is furthest below its target size."""
    if len(sizes) < 3:
        raise SystemExit(f"Need at least 3 different videos (train/val/test), found {len(sizes)}. Record more sessions.")
    names, total = ["train", "val", "test"], sum(sizes.values())
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -sizes[g])
    have, out = dict.fromkeys(names, 0), {}
    for i, g in enumerate(order):
        empty = [n for n in names if not have[n]]
        pool = empty if empty and len(order) - i <= len(empty) else names
        pick = max(pool, key=lambda n: ratios[names.index(n)] - have[n] / total)
        out[g], have[pick] = pick, have[pick] + sizes[g]
    return out


def check_label(path: Path) -> int:
    n = 0
    for i, line in enumerate(path.read_text().splitlines(), 1):
        v = line.split()
        if not v:
            continue
        if len(v) != 5 or int(v[0]) not in NAMES or not all(0 <= float(x) <= 1 for x in v[1:]):
            raise SystemExit(f"Bad label {path}:{i}: {line!r}")
        n += int(v[0]) == 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("datasets/raw"), help="folder with images/ and labels/")
    ap.add_argument("--out", type=Path, default=Path("datasets/bags"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    groups, unlabelled, bags = defaultdict(list), 0, 0
    for p in sorted((a.raw / "images").iterdir()):
        lab = a.raw / "labels" / f"{p.stem}.txt"
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if not lab.exists():
            unlabelled += 1       # an EMPTY txt means "nothing here"; no txt means "not labelled"
            continue
        bags += check_label(lab)
        groups[p.stem.split("__")[0]].append((p, lab))
    plan = split_groups({g: len(v) for g, v in groups.items()}, seed=a.seed)
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists. Choose another --out or remove it yourself first.")
    for g, items in groups.items():
        for img, lab in items:
            for kind, f in (("images", img), ("labels", lab)):
                d = a.out / kind / plan[g]
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d / f.name)
    (a.out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(a.out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": NAMES}, sort_keys=False))
    for s in ("train", "val", "test"):
        print(s, sum(len(groups[g]) for g in groups if plan[g] == s), "pictures from", sorted(g for g in plan if plan[g] == s))
    print("bag boxes:", bags, "| pictures without a label file (skipped):", unlabelled)
    if bags < 1500:
        print("WARNING: under 1500 bag boxes. Expect weak results; label more footage.")
