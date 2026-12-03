"""Step 1: keep only crashes that involve the dashcam (ego) vehicle, and split them
into labelling assignments for the team.

Usage:
    python src/filter_clips.py --data-root /kaggle/input/car-crash-dataset-ccd \
        --labellers jade john james ethan carmen --overlap 0.1

Writes:
    data/clips.csv                 every ego-involved crash clip + CCD metadata
    data/assignments/<name>.txt    the clip IDs each person labels
"""
import argparse
import random

import pandas as pd

from common import ROOT, ensure_dir, find_file, parse_crash_annotations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing Crash-1500.txt somewhere inside")
    ap.add_argument("--labellers", nargs="+", required=True)
    ap.add_argument("--overlap", type=float, default=0.10,
                    help="share of clips labelled by two people (for the agreement check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-list", help="text file of clip IDs to keep (e.g. data/video_list.txt). "
                    "If given, replaces the egoinvolve filter.")
    args = ap.parse_args()

    annot = find_file(args.data_root, "Crash-1500.txt")
    if annot is None:
        raise SystemExit(f"Crash-1500.txt not found under {args.data_root}")
    rows = parse_crash_annotations(annot)
    df = pd.DataFrame(rows)
    print(f"Parsed {len(df)} crash clips from {annot}")

    if args.clip_list:
        keep = {l.strip().zfill(6) for l in open(args.clip_list) if l.strip()}
        ego = df[df["clip_id"].isin(keep)].drop(columns=["ego"]).reset_index(drop=True)
        print(f"Kept {len(ego)} clips from {args.clip_list} (dropped {len(df) - len(ego)})")
        missing = keep - set(ego["clip_id"])
        if missing:
            print(f"[warn] {len(missing)} listed IDs not in the annotation file, e.g. {sorted(missing)[:3]}")
    else:
        ego = df[df["ego"]].drop(columns=["ego"]).reset_index(drop=True)
        print(f"Ego-involved: {len(ego)}  (dropped {len(df) - len(ego)} where the dashcam car isn't in the crash)")
    print(ego[["timing", "weather"]].value_counts().to_string())

    out = ensure_dir(ROOT / "data")
    ego.to_csv(out / "clips.csv", index=False)

    # Assign clips round-robin, then give a random overlap set to a second person.
    rng = random.Random(args.seed)
    ids = ego["clip_id"].tolist()
    rng.shuffle(ids)
    people = args.labellers
    assign = {p: [] for p in people}
    for i, cid in enumerate(ids):
        assign[people[i % len(people)]].append(cid)
    n_overlap = int(len(ids) * args.overlap)
    for i, cid in enumerate(ids[:n_overlap]):
        owner = people[i % len(people)]
        second = people[(i + 1) % len(people)]  # always someone other than the owner
        assign[second].append(cid)

    adir = ensure_dir(out / "assignments")
    for p, clips in assign.items():
        (adir / f"{p}.txt").write_text("\n".join(sorted(clips)) + "\n")
        print(f"  {p}: {len(clips)} clips")
    print(f"{n_overlap} clips are double-labelled. Assignments in {adir}")


if __name__ == "__main__":
    main()
