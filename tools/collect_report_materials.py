"""Gather everything needed to write the report into report_materials/.

    python tools/collect_report_materials.py

Copies (does not move) results, data, configs and environment info, and generates
dataset_stats.md and environment.txt. Re-run after the final `--final` test run to refresh it.
"""
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_materials"


def copy(src, dst):
    src = ROOT / src
    if not src.exists():
        print(f"[skip] {src.relative_to(ROOT)} not found")
        return
    dst = OUT / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "preds"))
    else:
        shutil.copy2(src, dst)


def md_table(t):
    """DataFrame -> markdown table (avoids needing the optional tabulate package)."""
    t = t.reset_index()
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def dataset_stats():
    clips = pd.read_csv(ROOT / "data" / "clips.csv", dtype=str)
    labels = pd.read_csv(ROOT / "data" / "labels_v1.csv", dtype=str)
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv", dtype=str)
    df = clips.merge(labels[["clip_id", "label", "labeller"]], on="clip_id").merge(split, on="clip_id", how="left")
    md = ["# Dataset statistics (for the Data section)\n",
          f"Clips in study: {len(clips)}. Source: CCD (Kaggle), two-car crashes involving the dashcam car, filtered by hand.\n",
          "## Labels by labeller", "", md_table(df.pivot_table(index="labeller", columns="label", values="clip_id",
                                                    aggfunc="count", fill_value=0, margins=True)), "",
          "## Labels by split (unclear clips have their own split)", "",
          md_table(df.pivot_table(index="split", columns="label", values="clip_id", aggfunc="count",
                         fill_value=0, margins=True)), "",
          "## Trainable clips (ego/other) by timing and weather", ""]
    use = df[df.label.isin(["ego", "other"])]
    for col in ["timing", "weather"]:
        t = use.pivot_table(index=col, columns="label", values="clip_id", aggfunc="count", fill_value=0)
        t["ego share"] = (t["ego"] / (t["ego"] + t["other"])).round(2)
        md += [f"**{col}**", "", md_table(t), ""]
    md.append(f"Distinct source YouTube videos among trainable clips: {use.youtube_id.nunique()}")
    (OUT / "dataset_stats.md").write_text("\n".join(md) + "\n")


def environment():
    def sh(*a):
        try:
            return subprocess.check_output(a, cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unavailable"
    lines = [f"python {platform.python_version()} on {platform.platform()}",
             f"git commit: {sh('git', 'rev-parse', 'HEAD')}  branch: {sh('git', 'rev-parse', '--abbrev-ref', 'HEAD')}", ""]
    for pkg in ["torch", "torchvision", "opencv-python", "numpy", "pandas", "scikit-learn", "matplotlib", "PyYAML"]:
        try:
            lines.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg}: not installed")
    lines += ["", "Command to reproduce everything: python run_all.py --final", "Random seeds: 0, 1, 2 (see configs/)"]
    (OUT / "environment.txt").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    copy("CrashVision_Project_Summary.pdf", "CrashVision_Project_Summary.pdf")
    copy("results/report", "results")
    copy("results/experiment_log.csv", "results/experiment_log.csv")
    for f in ["labels_v1.csv", "clips.csv", "video_list.txt"]:
        copy(f"data/{f}", f"data/{f}")
    copy("data/labels", "data/labels")
    copy("data/assignments", "data/assignments")
    copy("splits/split_v1.csv", "data/split_v1.csv")
    copy("configs", "reproducibility/configs")
    copy("requirements.txt", "reproducibility/requirements.txt")
    copy("decisions.md", "reproducibility/decisions.md")
    copy("docs/LABELLING.md", "reproducibility/LABELLING.md")
    dataset_stats()
    environment()
    print(f"report materials in {OUT}")


if __name__ == "__main__":
    main()
