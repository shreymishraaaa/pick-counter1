"""Step 6. List trained models and choose the one the app uses.

  python -m training.checkpoints list
  python -m training.checkpoints promote runs/bags/<name>/weights/best.pt
"""
import json
import shutil
import sys
import time
from pathlib import Path

from config.loader import ROOT, load_settings, resolve


def info(w: Path):
    m = w.parent.parent / "metrics_test.json"
    return json.loads(m.read_text()) if m.exists() else None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for w in sorted((ROOT / "runs" / "bags").glob("*/weights/best.pt")):
            m = info(w)
            print(w.relative_to(ROOT), "| bag:", m["per_class"].get("bag") if m else "NOT MEASURED (run training.validate)")
    elif cmd == "promote" and len(sys.argv) > 2:
        src, dst = Path(sys.argv[2]), resolve(load_settings()["detector"]["custom_weights"])
        if info(src) is None:
            print("WARNING: this model has no test-set measurement yet")
        if dst.exists():                      # keep the old one so you can go back
            shutil.copy2(dst, dst.with_name(f"{dst.stem}_{time.strftime('%Y%m%d_%H%M%S')}.pt"))
        shutil.copy2(src, dst)
        print("The app will use", dst, "after a restart")
    else:
        raise SystemExit(__doc__)
