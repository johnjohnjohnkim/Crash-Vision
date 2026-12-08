"""Step 4: lock the train / val / test split. Run ONCE, commit the file, never change it.

- 20% test, then the remaining 80% split 85/15 into train / val (as in the proposal)
- Stratified by label so every split has the same ego/other ratio
- Grouped by YouTube video, so two clips cut from the same source video can never
  land in different splits (that would leak the answer)
- 'unclear' clips get their own split: never trained on, used only for the confidence check

Usage:
    python src/make_splits.py --labels data/labels_v1.csv --out splits/split_v1.csv
"""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import ROOT, ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels_v1.csv"))
    ap.add_argument("--clips", default=str(ROOT / "data" / "clips.csv"))
    ap.add_argument("--out", default=str(ROOT / "splits" / "split_v1.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels, dtype={"clip_id": str})
    clips = pd.read_csv(args.clips, dtype={"clip_id": str, "youtube_id": str})
    df = labels.merge(clips, on="clip_id", how="left")
    df["youtube_id"] = df["youtube_id"].fillna(df["clip_id"])

    use = df[df["label"].isin(["ego", "other"])].reset_index(drop=True)
    y = (use["label"] == "ego").astype(int)

    # 5 folds -> one fold is ~20% test
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    trval_idx, test_idx = next(sgkf.split(use, y, groups=use["youtube_id"]))
    split = pd.Series("train", index=use.index)
    split[test_idx] = "test"

    # ~7 folds of the remaining 80% -> one fold is ~15% val
    trval = use.loc[trval_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    _, val_rel = next(sgkf2.split(trval, y[trval_idx], groups=trval["youtube_id"]))
    split[trval.index[val_rel]] = "val"
    use["split"] = split

    unclear = df[df["label"] == "unclear"].copy()
    unclear["split"] = "unclear"
    out = pd.concat([use, unclear])[["clip_id", "split"]]

    ensure_dir(ROOT / "splits")
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")
    print(pd.crosstab(use["split"], use["label"], margins=True).to_string())
    print(f"unclear (confidence check only): {len(unclear)}")
    overlap = set(use[use.split == "train"].youtube_id) & set(use[use.split == "test"].youtube_id)
    print(f"YouTube videos shared between train and test: {len(overlap)} (should be 0)")


if __name__ == "__main__":
    main()
