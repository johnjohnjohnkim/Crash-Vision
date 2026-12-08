"""Loads cached [50, 512] features + labels for one split."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_TO_Y = {"other": 0, "ego": 1}  # model predicts P(dashcam car at fault)


def load_split(features_dir, labels_csv, split_csv, clips_csv, split):
    """Return (X [N,50,512] float32, y [N], meta DataFrame) for one split."""
    labels = pd.read_csv(labels_csv, dtype={"clip_id": str})
    splits = pd.read_csv(split_csv, dtype={"clip_id": str})
    clips = pd.read_csv(clips_csv, dtype={"clip_id": str})
    df = splits[splits["split"] == split].merge(labels, on="clip_id").merge(clips, on="clip_id", how="left")
    X = np.stack([np.load(f"{features_dir}/{cid}.npy").astype(np.float32) for cid in df["clip_id"]])
    y = df["label"].map(LABEL_TO_Y).fillna(-1).astype(int).to_numpy()  # -1 for 'unclear'
    return X, y, df.reset_index(drop=True)


class FeatureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X))
        self.y = torch.from_numpy(y.copy()).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]
