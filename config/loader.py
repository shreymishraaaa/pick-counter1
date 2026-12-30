"""Loads config/settings.yaml into a plain dictionary."""
import copy
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_settings(overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text())
    if os.environ.get("BAGCOUNT_SETTINGS"):    # a second file that replaces some values
        cfg = deep_merge(cfg, yaml.safe_load((ROOT / os.environ["BAGCOUNT_SETTINGS"]).read_text()))
    if os.environ.get("BAGCOUNT_DB_URL"):      # hosting services leave out the driver name
        cfg["database"]["url"] = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", os.environ["BAGCOUNT_DB_URL"])
    return deep_merge(cfg, overrides or {})


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
