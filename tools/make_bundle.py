"""Zip everything the cloud run needs (code, configs, clip list, labels) into one file.

    python tools/make_bundle.py            # -> crashvision_bundle.zip in the repo root

Upload it to Kaggle as a private dataset (Datasets -> New Dataset). Videos are NOT included:
the notebook uses the public CCD dataset that Kaggle already hosts.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["run_all.py", "requirements.txt", "src", "configs", "data", "splits"]

out = ROOT / "crashvision_bundle.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        p = ROOT / item
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                z.write(f, f.relative_to(ROOT)); n += 1
n_labels = len(list((ROOT / "data" / "labels").glob("*.csv")))
print(f"Wrote {out} ({n} files, {n_labels} label files: {[f.stem for f in (ROOT / 'data' / 'labels').glob('*.csv')]})")
