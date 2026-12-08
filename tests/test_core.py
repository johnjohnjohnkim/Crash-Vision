"""Fast smoke tests (no videos or GPU needed):  python -m unittest discover -s tests -v"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import parse_crash_annotations  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from models import GRUClassifier, MajorityClass, PooledLogReg  # noqa: E402
from tree_models import PooledTrees, summarise  # noqa: E402


def fake_features(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, 50, 512)).astype(np.float32)
    X[y == 1, :, :8] += 1.5                       # a learnable signal
    return X, y


class TestModels(unittest.TestCase):
    def test_summarise_shape(self):
        X, _ = fake_features(6)
        self.assertEqual(summarise(X).shape, (6, 2048))

    def test_models_fit_and_output_probabilities(self):
        X, y = fake_features()
        for m in [MajorityClass(), PooledLogReg(), PooledTrees("rf", n_estimators=20), PooledTrees("gbt", max_iter=20)]:
            p = m.fit(X, y).predict_proba(X)
            self.assertEqual(p.shape, (len(y),))
            self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_logreg_learns_planted_signal(self):
        X, y = fake_features()
        acc = ((PooledLogReg().fit(X, y).predict_proba(X) >= 0.5) == y).mean()
        self.assertGreater(acc, 0.9)

    def test_gru_forward_shape(self):
        import torch
        out = GRUClassifier()(torch.zeros(4, 50, 512))
        self.assertEqual(tuple(out.shape), (4,))


class TestMetrics(unittest.TestCase):
    def test_perfect_and_majority(self):
        y = np.array([0, 0, 0, 1])
        self.assertEqual(compute_metrics(y, y)["acc"], 1.0)
        m = compute_metrics(y, np.zeros(4))             # always 'other'
        self.assertEqual((m["acc"], m["f1"]), (0.75, 0.0))


class TestParsing(unittest.TestCase):
    def test_crash_annotation_line(self):
        line = "000001,[0, 0, 1, 1],000270,abcd,Day,Normal,True\n"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(line)
        r = parse_crash_annotations(f.name)[0]
        self.assertEqual((r["clip_id"], r["onset_frame"], r["timing"], r["ego"]), ("000001", 2, "Day", True))


class TestSplit(unittest.TestCase):
    def test_no_video_leaks_across_splits(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(1)
            ids = [f"{i:06d}" for i in range(1, 201)]
            clips = pd.DataFrame({"clip_id": ids, "youtube_id": [f"yt{i // 2}" for i in range(200)],
                                  "timing": "Day", "weather": "Normal", "onset_frame": 30})
            labels = pd.DataFrame({"clip_id": ids, "label": rng.choice(["ego", "other"], 200, p=[.25, .75]),
                                   "labeller": "a"})
            clips.to_csv(d / "clips.csv", index=False); labels.to_csv(d / "labels.csv", index=False)
            subprocess.run([sys.executable, str(ROOT / "src" / "make_splits.py"), "--labels", str(d / "labels.csv"),
                            "--clips", str(d / "clips.csv"), "--out", str(d / "split.csv")],
                           check=True, capture_output=True, cwd=ROOT)
            s = pd.read_csv(d / "split.csv", dtype=str).merge(clips, on="clip_id")
            groups = {k: set(g.youtube_id) for k, g in s.groupby("split")}
            self.assertEqual(set(groups), {"train", "val", "test"})
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["train"] & groups["val"])
            self.assertFalse(groups["val"] & groups["test"])


class TestLockedFiles(unittest.TestCase):
    def test_repo_split_matches_labels(self):
        lab, sp = ROOT / "data" / "labels_v1.csv", ROOT / "splits" / "split_v1.csv"
        if not (lab.exists() and sp.exists()):
            self.skipTest("v1 files not present")
        l = pd.read_csv(lab, dtype=str); s = pd.read_csv(sp, dtype=str)
        trainable = set(l[l.label.isin(["ego", "other"])].clip_id)
        self.assertEqual(trainable, set(s[s.split.isin(["train", "val", "test"])].clip_id))
        self.assertTrue(s.clip_id.is_unique)


if __name__ == "__main__":
    unittest.main()
