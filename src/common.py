"""Shared helpers: seeding, config loading, CCD annotation parsing."""
import os
import random
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# One line of Crash-1500.txt looks like:
#   000001,[0, 0, ..., 1, 1],000270,<youtubeID>,Day,Normal,True
# The frame-label list contains commas, so we parse it with a regex instead of csv.
_ANNOT_RE = re.compile(
    r"^\s*(?P<vid>\d+)\s*,\s*\[(?P<bin>[^\]]*)\]\s*,\s*(?P<start>[^,]*),"
    r"\s*(?P<yt>[^,]*),\s*(?P<timing>[^,]*),\s*(?P<weather>[^,]*),\s*(?P<ego>[^,]*)\s*$"
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "no-git"


def parse_crash_annotations(path: str) -> list[dict]:
    """Parse CCD's Crash-1500.txt into a list of dicts."""
    rows = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            m = _ANNOT_RE.match(line)
            if not m:
                print(f"[warn] could not parse line {line_no}: {line[:80]!r}")
                continue
            frames = [int(x) for x in m["bin"].replace(" ", "").split(",") if x != ""]
            onset = frames.index(1) if 1 in frames else -1
            rows.append({
                "clip_id": m["vid"].zfill(6),
                "youtube_id": m["yt"].strip(),
                "timing": m["timing"].strip(),     # Day / Night
                "weather": m["weather"].strip(),   # Normal / Snowy / Rainy
                "ego": m["ego"].strip().lower() in ("true", "1", "yes"),
                "onset_frame": onset,              # first frame labelled as accident
            })
    return rows


def find_file(root: str, name: str) -> Path | None:
    """Find a file anywhere under root (Kaggle datasets nest folders unpredictably)."""
    for p in Path(root).rglob(name):
        return p
    return None


def find_video(video_dir: str, clip_id: str) -> Path | None:
    for ext in (".mp4", ".avi", ".mov"):
        p = Path(video_dir) / f"{clip_id}{ext}"
        if p.exists():
            return p
    return None


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_or(key: str, default: str) -> str:
    return os.environ.get(key, default)
