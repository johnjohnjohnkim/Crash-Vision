import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(y, p, threshold=0.5):
    """Accuracy / precision / recall / F1 with 'ego at fault' as the positive class.
    Also reports macro-F1, which is fairer if the labels are imbalanced."""
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "acc": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "n": len(y),
    }
