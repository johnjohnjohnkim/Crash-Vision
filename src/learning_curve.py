"""Learning curve: does more training data help? (validation only, never touches test)

Trains each model on 10/25/50/75/100% of the training clips (stratified subsample, several
repeats) and scores it on BOTH the training subset and the validation set.

  - val still rising at 100%   -> more labelled clips would help (data-limited)
  - val flat, train high       -> overfitting, features carry little signal
  - val flat, train also low   -> features can't separate the classes (representation-limited)

Usage:
    python src/learning_curve.py                      # m1, m2_gru, m4_gbt, 5 repeats
    python src/learning_curve.py --models m1 m2_gru --repeats 3

Writes results/report/learning_curve.{csv,md,png}
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import ROOT, ensure_dir, load_config, set_seed
from dataset import load_split
from metrics import compute_metrics
from models import PooledLogReg
from train import predict_gru, train_gru
from tree_models import PooledTrees

CONFIGS = {"m1": "configs/m1.yaml", "m2_gru": "configs/m2_gru.yaml", "m4_gbt": "configs/m4_gbt.yaml",
           "m3_rf": "configs/m3_rf.yaml"}
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.0]


def subsample(y, frac, rng):
    """Stratified: keep `frac` of each class (at least 3 per class)."""
    keep = []
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        n = min(len(idx), max(3, int(round(frac * len(idx)))))
        keep.append(rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(keep))


def fit_predict(name, cfg, Xtr, ytr, Xva, yva, seed, device):
    """Train one model, return a predict function."""
    set_seed(seed)
    if name == "m1":
        m = PooledLogReg(C=cfg.get("C", 1.0)).fit(Xtr, ytr)
        return m.predict_proba
    if name == "m2_gru":
        m = train_gru(cfg, Xtr, ytr, Xva, yva, device)
        return lambda X: predict_gru(m, X, device)
    m = PooledTrees.from_config(cfg, seed).fit(Xtr, ytr)  # m3_rf / m4_gbt
    return m.predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["m1", "m2_gru", "m4_gbt"], choices=list(CONFIGS))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--features", default=os.environ.get("FEATURES_DIR", str(ROOT / "features")))
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels_v1.csv"))
    ap.add_argument("--split", default=str(ROOT / "splits" / "split_v1.csv"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = dict(features_dir=args.features, labels_csv=args.labels, split_csv=args.split,
                 clips_csv=str(ROOT / "data" / "clips.csv"))
    Xtr, ytr, _ = load_split(**paths, split="train")   # NOTE: 'test' is deliberately never loaded
    Xva, yva, _ = load_split(**paths, split="val")
    print(f"train {len(ytr)} ({int(ytr.sum())} ego) | val {len(yva)} ({int(yva.sum())} ego) | device {device}")

    rows = []
    for name in args.models:
        cfg = load_config(str(ROOT / CONFIGS[name]))
        for frac in FRACTIONS:
            for rep in range(args.repeats):
                rng = np.random.default_rng(1000 * rep + int(frac * 100))
                idx = subsample(ytr, frac, rng)
                predict = fit_predict(name, cfg, Xtr[idx], ytr[idx], Xva, yva, rep, device)
                tr = compute_metrics(ytr[idx], predict(Xtr[idx]))
                va = compute_metrics(yva, predict(Xva))
                rows.append({"model": name, "frac": frac, "n_train": len(idx), "repeat": rep,
                             **{f"train_{k}": v for k, v in tr.items() if k != "n"},
                             **{f"val_{k}": v for k, v in va.items() if k != "n"}})
            sub = [r for r in rows if r["model"] == name and r["frac"] == frac]
            print(f"  {name:7s} {frac:>4.0%} (n={sub[0]['n_train']:3d})  "
                  f"train macro-F1 {np.mean([r['train_macro_f1'] for r in sub]):.3f}  "
                  f"val macro-F1 {np.mean([r['val_macro_f1'] for r in sub]):.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = ensure_dir(ROOT / "results" / "report")
    df.to_csv(out / "learning_curve.csv", index=False)

    g = df.groupby(["model", "frac", "n_train"]).agg(
        train_mf1=("train_macro_f1", "mean"), val_mf1=("val_macro_f1", "mean"),
        val_mf1_sd=("val_macro_f1", "std"), val_recall=("val_recall", "mean"),
        val_acc=("val_acc", "mean")).reset_index()
    lines = ["# Learning curve (validation only)\n",
             f"Mean over {args.repeats} stratified subsamples. Val has only {int(yva.sum())} ego clips, so expect noise.\n",
             "| Model | % of train | n | train macro-F1 | val macro-F1 (± sd) | val ego recall | val acc |",
             "|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        lines.append(f"| {r.model} | {r.frac:.0%} | {r.n_train} | {r.train_mf1:.3f} | "
                     f"{r.val_mf1:.3f} ± {0 if np.isnan(r.val_mf1_sd) else r.val_mf1_sd:.3f} | "
                     f"{r.val_recall:.3f} | {r.val_acc:.3f} |")
    (out / "learning_curve.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, len(args.models), figsize=(4.2 * len(args.models), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), args.models):
        s = g[g.model == name]
        ax.plot(s.n_train, s.train_mf1, marker="o", label="train")
        ax.errorbar(s.n_train, s.val_mf1, yerr=s.val_mf1_sd.fillna(0), marker="o", capsize=3, label="val")
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_title(name); ax.set_xlabel("training clips"); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("macro-F1"); np.atleast_1d(axes)[0].legend()
    fig.tight_layout(); fig.savefig(out / "learning_curve.png", dpi=150); plt.close(fig)
    print(f"\nWrote {out}/learning_curve.(csv|md|png)")


if __name__ == "__main__":
    main()
