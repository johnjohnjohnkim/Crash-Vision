"""Step 5: train a model from a config, over several seeds, and log every run.

Usage:
    python src/train.py --config configs/m2_gru.yaml            # tune: val only
    python src/train.py --config configs/m2_gru.yaml --final    # also score the locked test set

Every run appends one row to results/experiment_log.csv and saves per-clip
predictions to results/preds/ (evaluate.py turns those into tables and plots).
Only use --final once you've picked your settings on validation.
"""
import argparse
import copy
import csv
import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import ROOT, ensure_dir, git_commit, load_config, set_seed
from dataset import FeatureDataset, load_split
from metrics import compute_metrics
from models import GRUClassifier, MajorityClass, PooledLogReg
from tree_models import PooledTrees


def train_gru(cfg, Xtr, ytr, Xva, yva, device):
    m = GRUClassifier(hidden=cfg.get("hidden", 128), dropout=cfg.get("dropout", 0.3),
                      bidirectional=cfg.get("bidirectional", False)).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4))
    # Weight the loss by label ratio so the model can't win by always guessing the bigger class.
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dl = DataLoader(FeatureDataset(Xtr, ytr), batch_size=cfg.get("batch_size", 32), shuffle=True)

    best, best_state, bad = -1, None, 0
    for epoch in range(cfg.get("epochs", 50)):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(m(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        pva = predict_gru(m, Xva, device)
        f1 = compute_metrics(yva, pva)["macro_f1"]
        if f1 > best:
            best, best_state, bad = f1, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.get("patience", 8):
                break
    m.load_state_dict(best_state)
    print(f"    stopped after epoch {epoch + 1}, best val macro-F1 {best:.3f}")
    return m


@torch.no_grad()
def predict_gru(m, X, device):
    m.eval()
    out = []
    for i in range(0, len(X), 256):
        out.append(torch.sigmoid(m(torch.from_numpy(X[i:i + 256]).to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--final", action="store_true", help="also evaluate on the locked test set")
    ap.add_argument("--features", help="override features_dir from config")
    ap.add_argument("--labels", help="override labels csv from config (e.g. data/labels_v1.csv)")
    ap.add_argument("--split", help="override split csv from config (e.g. splits/split_v1.csv)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = cfg["name"]
    feats = args.features or os.environ.get("FEATURES_DIR") or cfg.get("features_dir", str(ROOT / "features"))
    paths = dict(features_dir=feats,
                 labels_csv=str(ROOT / (args.labels or cfg.get("labels", "data/labels_v1.csv"))),
                 split_csv=str(ROOT / (args.split or cfg.get("split", "splits/split_v1.csv"))),
                 clips_csv=str(ROOT / "data" / "clips.csv"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Xtr, ytr, _ = load_split(**paths, split="train")
    Xva, yva, mva = load_split(**paths, split="val")
    print(f"[{name}] train {len(ytr)} (ego share {ytr.mean():.2f}) | val {len(yva)} | device {device}")
    eval_splits = {"val": (Xva, yva, mva)}
    if args.final:
        Xte, yte, mte = load_split(**paths, split="test")
        eval_splits["test"] = (Xte, yte, mte)
        try:
            Xun, yun, mun = load_split(**paths, split="unclear")
            if len(yun):
                eval_splits["unclear"] = (Xun, yun, mun)
        except ValueError:
            pass  # no unclear clips

    pred_dir = ensure_dir(ROOT / "results" / "preds")
    log_path = ROOT / "results" / "experiment_log.csv"
    for seed in cfg.get("seeds", [0, 1, 2]):
        set_seed(seed)
        kind = cfg["model"]
        print(f"  seed {seed}")
        if kind == "m0":
            m = MajorityClass().fit(Xtr, ytr)
            predict = m.predict_proba
        elif kind == "m1":
            m = PooledLogReg(C=cfg.get("C", 1.0)).fit(Xtr, ytr)
            predict = m.predict_proba
        elif kind == "m2":
            m = train_gru(cfg, Xtr, ytr, Xva, yva, device)
            predict = lambda X, m=m: predict_gru(m, X, device)
        elif kind in ("m3", "m4"):
            m = PooledTrees.from_config(cfg, seed).fit(Xtr, ytr)
            predict = m.predict_proba
        else:
            raise ValueError(f"unknown model {kind}")

        row = {"date": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
               "config": Path(args.config).name, "name": name, "seed": seed}
        if kind in ("m3", "m4") and m.block_importance():
            row["rf_block_importance"] = str(m.block_importance())
            print(f"    importance by clip summary: {m.block_importance()}")
        for split, (X, y, meta) in eval_splits.items():
            p = predict(X)
            out = meta[["clip_id", "timing", "weather"]].copy()
            out["y"], out["p"] = y, p
            out.to_csv(pred_dir / f"{name}_seed{seed}_{split}.csv", index=False)
            if split == "unclear":
                continue
            met = compute_metrics(y, p)
            row.update({f"{split}_{k}": round(v, 4) for k, v in met.items()})
            print(f"    {split}: acc {met['acc']:.3f}  f1 {met['f1']:.3f}  macro-f1 {met['macro_f1']:.3f}")

        new = not log_path.exists()
        cols = list(row.keys())
        if not new:
            old = pd.read_csv(log_path)
            cols = list(dict.fromkeys(list(old.columns) + cols))
            pd.concat([old, pd.DataFrame([row])])[cols].to_csv(log_path, index=False)
        else:
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    main()
