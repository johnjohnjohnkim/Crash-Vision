"""Model ladder. M0 and M1 are scikit-learn; M2 is a small PyTorch GRU."""
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MajorityClass:
    """M0: ignores the video, always predicts the training set's most common label."""

    def fit(self, X, y):
        self.p = float(np.mean(y))  # share of 'ego' in training
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.p)


class PooledLogReg:
    """M1: average the 50 frame features (loses event order), then logistic regression."""

    def __init__(self, C=1.0, class_weight="balanced"):
        self.clf = make_pipeline(StandardScaler(),
                                 LogisticRegression(C=C, class_weight=class_weight, max_iter=2000))

    def fit(self, X, y):
        self.clf.fit(X.mean(axis=1), y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(X.mean(axis=1))[:, 1]


class GRUClassifier(nn.Module):
    """M2: read the 50 frame features in order with a GRU, classify from the last state."""

    def __init__(self, in_dim=512, hidden=128, dropout=0.3, bidirectional=False):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop_in = nn.Dropout(dropout)
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, 1))

    def forward(self, x):                 # x: [B, 50, 512]
        x = self.drop_in(self.norm(x))
        _, h = self.gru(x)                 # h: [layers*dirs, B, hidden]
        h = torch.cat(list(h), dim=-1)     # [B, out_dim]
        return self.head(h).squeeze(-1)    # logits; sigmoid gives P(ego at fault)
