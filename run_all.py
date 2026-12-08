"""One command from annotated clips to finished results.

    python run_all.py                 # merge labels -> split -> features -> train m0-m4 -> report (val)
    python run_all.py --final         # ...then the locked test run + test report (do this ONCE)

Every stage is skipped if its output already exists, so it is safe to re-run after a crash
or a dropped connection. It refuses to start while labels are missing, and it never
overwrites a locked split or a merged labels file.

Run from anywhere; paths are resolved from this file. Videos are found automatically
(./videos/Crash-1500, Kaggle's /kaggle/input/...), or pass --videos.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RUNS = ["m0", "m1", "m2_gru", "m3_rf", "m4_gbt"]
CONFIGS = {"m0": "configs/m0.yaml", "m1": "configs/m1.yaml", "m2_gru": "configs/m2_gru.yaml",
           "m3_rf": "configs/m3_rf.yaml", "m4_gbt": "configs/m4_gbt.yaml"}


def step(msg):
    print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)


def run(script, *args):
    cmd = [sys.executable, str(SRC / script), *map(str, args)]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def find_videos(explicit):
    """Return a folder containing 000001.mp4 etc."""
    cands = [explicit] if explicit else []
    cands += [os.environ.get("VIDEOS"), ROOT / "videos" / "Crash-1500"]
    for c in filter(None, cands):
        if (Path(c) / "000001.mp4").exists():
            return Path(c)
    for base in ["/kaggle/input", "/content", Path.home() / "Downloads"]:
        if Path(base).exists():
            for p in Path(base).rglob("000001.mp4"):
                return p.parent
    return None


def check_labels(allow_partial):
    """Every clip in data/assignments/* must have a label in data/labels/*."""
    labelled = set()
    for f in (ROOT / "data" / "labels").glob("*.csv"):
        labelled |= set(pd.read_csv(f, dtype={"clip_id": str})["clip_id"].str.zfill(6))
    todo = {}
    for f in sorted((ROOT / "data" / "assignments").glob("*.txt")):
        ids = [l.strip().zfill(6) for l in f.read_text().split() if l.strip()]
        todo[f.stem] = [i for i in ids if i not in labelled]
        print(f"  {f.stem}: {len(ids) - len(todo[f.stem])}/{len(ids)} labelled")
    missing = sum(len(v) for v in todo.values())
    if missing and not allow_partial:
        raise SystemExit(
            f"\n{missing} assigned clips have no label yet. Put every labeller's CSV in data/labels/ "
            "and re-run.\n(For a throwaway dry run on what exists: --allow-partial, which writes "
            "to separate 'partial' files and never touches the locked v1 split.)")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="also train with --final and report on the locked test set")
    ap.add_argument("--version", default="v1", help="labels/split version (v1 = the real one)")
    ap.add_argument("--videos", help="folder with 000001.mp4 ... (auto-detected if omitted)")
    ap.add_argument("--features", default=os.environ.get("FEATURES_DIR", str(ROOT / "features")))
    ap.add_argument("--allow-partial", action="store_true", help="dry run with incomplete labels (version forced to 'partial')")
    args = ap.parse_args()

    version = "partial" if args.allow_partial else args.version
    labels = f"data/labels_{version}.csv"
    split = f"splits/split_{version}.csv"
    os.environ["FEATURES_DIR"] = args.features

    step("1/6 Check labels")
    missing = check_labels(args.allow_partial)
    if missing:
        print(f"[warn] dry run: {missing} clips unlabelled, results are NOT final")

    step("2/6 Merge labels")
    if (ROOT / labels).exists() and not args.allow_partial:
        print(f"{labels} already exists, reusing it (never overwritten; use --version v2 for new labels).")
    else:
        run("merge_labels.py", "--version", version)

    step("3/6 Lock train/val/test split")
    if (ROOT / split).exists() and not args.allow_partial:
        print(f"{split} already exists, reusing it (locked).")
    else:
        run("make_splits.py", "--labels", labels, "--out", split)

    step("4/6 Extract features (ResNet-18, resumable)")
    clip_ids = pd.read_csv(ROOT / "data" / "clips.csv", dtype={"clip_id": str})["clip_id"].str.zfill(6)
    have = sum((Path(args.features) / f"{c}.npy").exists() for c in clip_ids)
    if have == len(clip_ids):
        print(f"All {have} feature files already in {args.features}.")
    else:
        videos = find_videos(args.videos)
        if videos is None:
            raise SystemExit("Could not find the videos (a folder containing 000001.mp4). Pass --videos PATH.")
        print(f"Videos: {videos}")
        run("extract_features.py", "--videos", videos, "--out", args.features)
        have = sum((Path(args.features) / f"{c}.npy").exists() for c in clip_ids)
        if have < len(clip_ids):
            raise SystemExit(f"Only {have}/{len(clip_ids)} features extracted. See warnings above.")

    step("5/6 Train m0, m1, m2_gru, m3_rf, m4_gbt (validation) + report")
    for r in RUNS:
        run("train.py", "--config", CONFIGS[r], "--labels", labels, "--split", split, "--features", args.features)
    run("evaluate.py", "--runs", *RUNS, "--main", "m2_gru", "--split", "val")

    if args.final:
        step("6/6 FINAL: locked test set (run this once, don't tune afterwards)")
        for r in RUNS:
            run("train.py", "--config", CONFIGS[r], "--labels", labels, "--split", split,
                "--features", args.features, "--final")
        run("evaluate.py", "--runs", *RUNS, "--main", "m2_gru", "--split", "test")
    else:
        step("6/6 Skipped final test run (add --final when you're done tuning)")

    print(f"\nDone. Tables and figures: {ROOT / 'results' / 'report'}")


if __name__ == "__main__":
    main()
