"""Step 3: merge everyone's label files into one versioned labels file and
measure how often two people agree on the double-labelled clips.

Usage:
    python src/merge_labels.py --version v1

Reads data/labels/*.csv, writes data/labels_v1.csv with columns
clip_id, label, labeller, second_label, used_for_training
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / "labels").glob("*.csv"))
    if not files:
        raise SystemExit("No label files in data/labels/")
    all_labels = pd.concat([pd.read_csv(f, dtype={"clip_id": str}) for f in files])
    all_labels["clip_id"] = all_labels["clip_id"].str.zfill(6)
    print(f"Read {len(all_labels)} labels from {len(files)} files")

    merged = []
    pairs = []
    for cid, g in all_labels.groupby("clip_id"):
        g = g.reset_index(drop=True)
        first = g.loc[0]
        second = g.loc[1, "label"] if len(g) > 1 else ""
        label = first["label"]
        if second:
            pairs.append((first["label"], second))
            if second != label:
                label = "unclear"  # disagreement -> don't trust it for training
        merged.append({"clip_id": cid, "label": label, "labeller": first["labeller"],
                       "second_label": second})
    out = pd.DataFrame(merged)
    out["used_for_training"] = out["label"].isin(["ego", "other"])

    path = ROOT / "data" / f"labels_{args.version}.csv"
    out.to_csv(path, index=False)
    print(f"\nWrote {path}")
    print(out["label"].value_counts().to_string())
    print(f"Trainable (ego/other): {out['used_for_training'].sum()}")

    if pairs:
        a, b = zip(*pairs)
        agree = sum(x == y for x, y in pairs) / len(pairs)
        kappa = cohen_kappa_score(a, b)
        print(f"\nDouble-labelled clips: {len(pairs)}")
        print(f"Raw agreement: {agree:.1%}   Cohen's kappa: {kappa:.2f}")
        print("(Put both numbers in the report. Agreement is roughly the ceiling for model accuracy.)")


if __name__ == "__main__":
    main()
