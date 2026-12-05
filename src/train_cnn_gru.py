"""Frozen ResNet-18 frame features -> GRU -> ego/other fault classification.

Run from the repo root:
    python src/train_cnn_gru.py --labels data/labels/ethan.csv
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["ego", "other"]  # Model indices 0/1, unlike the labeller's keys 1/2.


def read_labels(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["clip_id"].zfill(6) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate clip IDs: merge labellers' CSVs first.")
    if any(r["label"] not in CLASSES + ["unclear", "exclude"] for r in rows):
        raise ValueError("Expected labels: ego, other, unclear, exclude.")
    kept = [
        (cid, CLASSES.index(r["label"])) for cid, r in zip(ids, rows)
        if r["label"] in CLASSES
        and r.get("used_for_training", "true").lower() not in ("false", "0")
    ]
    if not kept:
        raise ValueError("No ego/other labels available for training.")
    print(f"Using {len(kept)} labels; skipped {len(rows) - len(kept)} unclear/excluded rows.")
    return kept


def split_data(rows, metadata, seed):
    # Related clips must stay together, including when several clips share a source.
    with open(metadata, newline="") as f:
        sources = {r["clip_id"].zfill(6): r["youtube_id"] for r in csv.DictReader(f)}
    groups = np.array([sources[cid] for cid, _ in rows])
    y = np.array([label for _, label in rows])
    if any(not group.strip() for group in groups):
        raise ValueError("Every labelled clip needs a source ID in the metadata.")
    trainval, test = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(y, y, groups))
    train, val = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(
        y[trainval], y[trainval], groups[trainval]))
    splits = {"train": trainval[train], "val": trainval[val], "test": test}
    for name, indices in splits.items():
        if len(set(y[indices])) != 2:
            raise ValueError(f"{name} needs both classes; add labels or try another --seed.")
        print(f"{name}: {len(indices)} clips, ego/other={np.bincount(y[indices]).tolist()}")
    return splits


def load_clip(path, count):
    """Decode the whole clip, then sample evenly in chronological order."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Cannot decode video: {path}")
    indices = np.linspace(0, len(frames) - 1, count).astype(int)
    return torch.from_numpy(np.stack([frames[i] for i in indices])).permute(0, 3, 1, 2)


class CNNGRU(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.cnn = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn.fc = nn.Identity()  # Each frame becomes a vector of 512 features.
        self.cnn.requires_grad_(False)
        self.gru = nn.GRU(512, 128, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 2))

    @torch.no_grad()
    def encode(self, frames):
        self.cnn.eval()  # Keep pretrained batch-normalization statistics fixed.
        return self.cnn(frames)

    def forward(self, features):
        """Classify cached CNN features shaped [batch, frames, 512]."""
        _, hidden = self.gru(features)
        return self.head(hidden[-1])  # Raw logits; softmax is only for inference.


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth, probabilities = [], []
    for features, labels in loader:
        probabilities.append(model(features.to(device)).softmax(dim=1).cpu())
        truth.extend(labels.tolist())
    probabilities = torch.cat(probabilities).numpy()
    return np.array(truth), probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/labels/ethan.csv")
    parser.add_argument("--videos", type=Path, default=ROOT / "Crash-1500")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/clips.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cnn_gru")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.frames, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, frames, batch-size and lr must be positive")
    if (args.out / "best.pt").exists():
        parser.error("Output already contains best.pt; choose a new --out directory.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    rows = read_labels(args.labels)
    splits = split_data(rows, args.metadata, args.seed)
    paths = [next((args.videos / f"{cid}{ext}" for ext in (".mp4", ".avi")
                   if (args.videos / f"{cid}{ext}").is_file()), None) for cid, _ in rows]
    missing = [cid for (cid, _), path in zip(rows, paths) if path is None]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} labelled videos: {missing[:10]}")
    print(f"Device: {device}. Extracting frozen CNN features once...")
    model = CNNGRU().to(device)  # First run downloads ImageNet weights (~45 MB).
    transform = ResNet18_Weights.DEFAULT.transforms(resize_size=224, crop_size=224)
    features = []
    for i, path in enumerate(paths):
        frames = transform(load_clip(path, args.frames)).to(device)
        features.append(model.encode(frames).cpu())
        if (i + 1) % 25 == 0 or i + 1 == len(paths):
            print(f"Encoded {i + 1}/{len(paths)} clips", flush=True)
    features = torch.stack(features)
    labels = torch.tensor([label for _, label in rows])
    loaders = {
        name: DataLoader(TensorDataset(features[ids], labels[ids]),
                         batch_size=args.batch_size, shuffle=name == "train")
        for name, ids in splits.items()
    }  # num_workers=0 works directly on Windows.
    counts = torch.bincount(labels[splits["train"]], minlength=2).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.gru.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(y)
        truth, probabilities = evaluate(model, loaders["val"], device)
        score = f1_score(truth, probabilities.argmax(1), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(splits["train"]),
                        "val_macro_f1": float(score)})
        print(f"Epoch {epoch:02d}: loss={history[-1]['train_loss']:.4f}, val macro-F1={score:.3f}")
        if score > best_f1:
            best_f1 = score
            torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                        "frames": args.frames, "epoch": epoch,
                        "val_macro_f1": float(score)}, args.out / "best.pt")

    # Test only after selecting the checkpoint using validation macro-F1.
    model.load_state_dict(torch.load(args.out / "best.pt", map_location=device,
                                    weights_only=True)["model_state_dict"])
    truth, probabilities = evaluate(model, loaders["test"], device)
    predictions = probabilities.argmax(1)
    baseline = np.full(len(truth), int(counts.argmax()))
    report = classification_report(truth, predictions, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    print(classification_report(truth, predictions, labels=[0, 1], target_names=CLASSES,
                                zero_division=0))
    print(f"Test majority baseline accuracy: {accuracy_score(truth, baseline):.3f}")
    result = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "splits": {k: [rows[i][0] for i in ids] for k, ids in splits.items()},
              "history": history, "test": report,
              "baseline": classification_report(truth, baseline, labels=[0, 1],
                                                 target_names=CLASSES, output_dict=True,
                                                 zero_division=0)}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(args.out / "test_predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "label", "prediction", "p_ego", "p_other"])
        for index, target, prediction, probs in zip(splits["test"], truth, predictions, probabilities):
            writer.writerow([rows[index][0], CLASSES[target], CLASSES[prediction], *probs.tolist()])
    print(f"Saved checkpoint, metrics and test predictions to {args.out}")


if __name__ == "__main__":
    main()
