"""Train the main model (m2_gru) ONCE on the TRAIN split and save it for demo.py.

Uses train for fitting and val for early stopping + calibration only. Never loads the test split.

Usage:
    python src/save_model.py                       # -> models/m2_gru_demo.pt
"""
import argparse
import os

import torch

from common import ROOT, ensure_dir, git_commit, load_config, set_seed
from dataset import load_split
from evaluate import fit_temperature
from train import predict_gru, train_gru


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "m2_gru.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default=os.environ.get("FEATURES_DIR", str(ROOT / "features")))
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels_v1.csv"))
    ap.add_argument("--split", default=str(ROOT / "splits" / "split_v1.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "m2_gru_demo.pt"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = dict(features_dir=args.features, labels_csv=args.labels, split_csv=args.split,
                 clips_csv=str(ROOT / "data" / "clips.csv"))
    Xtr, ytr, _ = load_split(**paths, split="train")
    Xva, yva, _ = load_split(**paths, split="val")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(args.seed)
    model = train_gru(cfg, Xtr, ytr, Xva, yva, device)
    T = float(fit_temperature(predict_gru(model, Xva, device), yva))
    print(f"temperature fitted on val: T={T:.2f}")

    ensure_dir(os.path.dirname(args.out))
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "hidden": cfg.get("hidden", 128), "dropout": cfg.get("dropout", 0.3),
                "bidirectional": cfg.get("bidirectional", False),
                "temperature": T, "seed": args.seed, "commit": git_commit(),
                "trained_on": "train split only"}, args.out)
    print(f"saved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
