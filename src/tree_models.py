"""M3 / M4: frozen ResNet-18 features summarised per clip, then decision-tree ensembles (scikit-learn).

Same input as M1 and M2 (cached [50, 512] features per clip), same output (P(ego at fault)),
so all models are compared on the same split by evaluate.py.

M1 averages the 50 frames. These models keep a little more of the clip without modelling order:
    mean_all   average over all 50 frames          (what is in the scene)
    mean_last  average over the last 20 frames     (the last 2 s, where CCD places the crash)
    std_all    spread over the 50 frames           (how much the scene changes)
    motion     mean |frame_t - frame_t-1|          (cheap stand-in for braking / swerving)
-> one [2048] vector per clip.

M3 = random forest, M4 = gradient-boosted trees. Comparing them with M2 (GRU) asks whether the
ORDER of events matters or whether a summary of the frames is enough. The random forest also says
which part of the summary it relied on (block_importance), which is useful for the report.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

BLOCKS = ("mean_all", "mean_last", "std_all", "motion")


def summarise(X, last_frames=20):
    """[N, 50, 512] per-frame features -> [N, 2048] clip summary."""
    X = np.asarray(X, dtype=np.float32)
    last = X[:, -min(last_frames, X.shape[1]):]
    motion = np.abs(np.diff(X, axis=1)).mean(axis=1)
    return np.concatenate([X.mean(axis=1), last.mean(axis=1), X.std(axis=1), motion], axis=1)


class PooledTrees:
    """kind='rf' (M3) or 'gbt' (M4). fit(X, y) / predict_proba(X) -> P(ego), like M0 and M1."""

    def __init__(self, kind="rf", seed=0, last_frames=20, n_estimators=500, max_depth=None,
                 min_samples_leaf=1, learning_rate=0.1, max_iter=200):
        self.kind, self.last_frames = kind, last_frames
        if kind == "rf":
            self.clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                              min_samples_leaf=min_samples_leaf, max_features="sqrt",
                                              class_weight="balanced", n_jobs=-1, random_state=seed)
        elif kind == "gbt":
            self.clf = HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth,
                                                      max_iter=max_iter, class_weight="balanced",
                                                      random_state=seed)
        else:
            raise ValueError(f"kind must be 'rf' or 'gbt', got {kind!r}")

    @classmethod
    def from_config(cls, cfg, seed):
        keys = ("last_frames", "n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "max_iter")
        return cls(kind=cfg.get("trees", "rf"), seed=seed, **{k: cfg[k] for k in keys if k in cfg})

    def fit(self, X, y):
        self.clf.fit(summarise(X, self.last_frames), y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(summarise(X, self.last_frames))[:, 1]

    def block_importance(self):
        """Random forest only: share of importance per summary block (sums to 1)."""
        if self.kind != "rf":
            return None
        imp = self.clf.feature_importances_.reshape(len(BLOCKS), -1).sum(axis=1)
        return {b: round(float(v), 3) for b, v in zip(BLOCKS, imp)}
