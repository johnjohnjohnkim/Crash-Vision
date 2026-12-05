"""Step 6: turn saved predictions into every table and figure the report needs.

Usage:
    python src/evaluate.py --runs m0 m1 m2_gru --main m2_gru --split test

Writes to results/report/:
    summary.md            main table (mean ± std over seeds) + success check vs M0
    slices.md             day/night and weather breakdown (the failure test)
    confusion.png         confusion matrix for the main model
    coverage.png          accuracy vs share of clips answered (the 'uncertain' band)
    reliability.png       calibration plot before/after temperature scaling
    worst_mistakes.csv    10 most confident wrong predictions, for error analysis
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import ROOT, ensure_dir
from metrics import compute_metrics

PRED = ROOT / "results" / "preds"
KEYS = ["acc", "precision", "recall", "f1", "macro_f1"]


def load_runs(name, split):
    files = sorted(glob.glob(str(PRED / f"{name}_seed*_{split}.csv")))
    if not files:
        raise SystemExit(f"No predictions for {name} on {split}. Did you run train.py{' --final' if split != 'val' else ''}?")
    return [pd.read_csv(f, dtype={"clip_id": str}) for f in files]


def mean_prob(runs):
    """Average P(ego) across seeds -> one prediction per clip (used for plots)."""
    df = runs[0][["clip_id", "timing", "weather", "y"]].copy()
    df["p"] = np.mean([r["p"].to_numpy() for r in runs], axis=0)
    return df


def fmt(vals):
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(p, y):
    """Find T that minimises NLL of sigmoid(logit(p)/T) on validation. Grid search is plenty."""
    z = logit(p)
    best_t, best_nll = 1.0, np.inf
    for t in np.linspace(0.25, 5, 96):
        q = np.clip(1 / (1 + np.exp(-z / t)), 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if nll < best_nll:
            best_t, best_nll = t, nll
    return best_t


def ece(p, y, bins=10):
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names from the configs")
    ap.add_argument("--main", required=True, help="your main model's run name")
    ap.add_argument("--baseline", default="m0")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    out = ensure_dir(ROOT / "results" / "report")

    # ---- 1. Main comparison table ------------------------------------------------
    lines = [f"# Results on {args.split} (mean ± std over seeds, threshold 0.5)\n",
             "| Model | " + " | ".join(KEYS) + " | n |", "|" + "---|" * (len(KEYS) + 2)]
    per_model = {}
    for name in args.runs:
        mets = [compute_metrics(r["y"], r["p"]) for r in load_runs(name, args.split)]
        per_model[name] = mets
        lines.append(f"| {name} | " + " | ".join(fmt([m[k] for m in mets]) for k in KEYS)
                     + f" | {mets[0]['n']} |")
    if args.baseline in per_model and args.main in per_model:
        base = np.mean([m["acc"] for m in per_model[args.baseline]])
        main_acc = np.mean([m["acc"] for m in per_model[args.main]])
        main_f1 = np.mean([m["f1"] for m in per_model[args.main]])
        gain = (main_acc - base) * 100
        ok = gain >= 15 and main_f1 >= 0.75
        lines += ["", f"**Success check:** {args.main} beats {args.baseline} by {gain:.1f} points "
                  f"(target ≥ 15) with F1 {main_f1:.3f} (target ≥ 0.75) → **{'MET' if ok else 'NOT MET'}**"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- 2. Failure test: slices --------------------------------------------------
    sl = [f"# Slices on {args.split} (failure test)\n",
          "| Model | Slice | n | acc | f1 | ego share |", "|---|---|---|---|---|---|"]
    for name in args.runs:
        runs = load_runs(name, args.split)
        for col in ["timing", "weather"]:
            for val in sorted(runs[0][col].dropna().unique()):
                mets = [compute_metrics(r.loc[r[col] == val, "y"], r.loc[r[col] == val, "p"]) for r in runs]
                ego_share = runs[0].loc[runs[0][col] == val, "y"].mean()
                sl.append(f"| {name} | {col}={val} | {mets[0]['n']} | {fmt([m['acc'] for m in mets])} | "
                          f"{fmt([m['f1'] for m in mets])} | {ego_share:.2f} |")
    sl.append("\nSmall slices (n < 30) are noisy, so treat gaps there as hints, not proof. "
              "If 'ego share' differs a lot between slices, the model may be learning the slice, not the crash.")
    (out / "slices.md").write_text("\n".join(sl) + "\n")
    print("\n".join(sl))

    # ---- 3. Main model plots -----------------------------------------------------
    df = mean_prob(load_runs(args.main, args.split))
    y, p = df["y"].to_numpy(), df["p"].to_numpy()

    cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["other", "ego"]); ax.set_yticks([0, 1], ["other", "ego"])
    ax.set_xlabel("Predicted at fault"); ax.set_ylabel("Actually at fault")
    ax.set_title(f"{args.main} ({args.split})")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)

    # Coverage curve: widen the 'uncertain' band, see accuracy on what's left.
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    cov, acc = [], []
    for t in np.linspace(0.5, 0.95, 19):
        keep = conf >= t
        if keep.sum() < 5:
            break
        cov.append(keep.mean()); acc.append(correct[keep].mean())
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(cov, acc, marker="o")
    ax.set_xlabel("Share of clips answered (rest = 'uncertain, needs review')")
    ax.set_ylabel("Accuracy on answered clips"); ax.invert_xaxis(); ax.grid(alpha=0.3)
    ax.set_title("Coverage vs accuracy")
    fig.tight_layout(); fig.savefig(out / "coverage.png", dpi=150); plt.close(fig)

    # Calibration: fit temperature on val, apply to this split.
    val = mean_prob(load_runs(args.main, "val"))
    T = fit_temperature(val["p"].to_numpy(), val["y"].to_numpy())
    p_cal = 1 / (1 + np.exp(-logit(p) / T))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for probs, lab in [(p, f"raw (ECE {ece(p, y):.3f})"), (p_cal, f"T={T:.2f} (ECE {ece(p_cal, y):.3f})")]:
        c = np.maximum(probs, 1 - probs); ok = ((probs >= 0.5).astype(int) == y)
        edges = np.linspace(0.5, 1, 6); xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (c >= lo) & (c <= hi)
            if m.sum() >= 3:
                xs.append(c[m].mean()); ys.append(ok[m].mean())
        ax.plot(xs, ys, marker="o", label=lab)
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Actual accuracy"); ax.legend(fontsize=8)
    ax.set_title("Reliability"); fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=150); plt.close(fig)

    # Error analysis: most confident mistakes.
    df["confidence"] = conf
    df["pred"] = np.where(p >= 0.5, "ego", "other")
    df["truth"] = np.where(y == 1, "ego", "other")
    wrong = df[df["pred"] != df["truth"]].sort_values("confidence", ascending=False).head(10)
    wrong[["clip_id", "truth", "pred", "confidence", "timing", "weather"]].assign(what_it_missed="") \
        .to_csv(out / "worst_mistakes.csv", index=False)

    # Sanity check: 'unclear' clips should get lower confidence than clear ones.
    try:
        un = mean_prob(load_runs(args.main, "unclear"))
        cu = np.maximum(un["p"], 1 - un["p"]).mean()
        print(f"\nMean confidence: clear clips {conf.mean():.3f} vs 'unclear' clips {cu:.3f} "
              f"(unclear should be lower)")
    except SystemExit:
        pass
    print(f"\nTemperature fitted on val: T={T:.2f}. Figures and tables in {out}")


if __name__ == "__main__":
    main()
