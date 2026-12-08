"""Step 2: turn every clip into a [50, 512] feature array with a frozen ResNet-18.

This is the only GPU-heavy step and it runs ONCE. Everything after it trains on
these small arrays in minutes. It doesn't need labels, so run it while the team
is still labelling.

Usage (Kaggle):
    python src/extract_features.py --videos /kaggle/input/.../Crash-1500 \
        --out /kaggle/working/features

Resumable: clips whose .npy already exists are skipped.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision

from common import ROOT, ensure_dir, find_video

N_FRAMES = 50
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_clip(path, n_frames=N_FRAMES, size=224):
    """Decode a clip into a [n_frames, 3, 224, 224] normalized tensor."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if not frames:
        return None
    # Pad (repeat last frame) or evenly subsample so every clip has exactly n_frames.
    if len(frames) < n_frames:
        frames += [frames[-1]] * (n_frames - len(frames))
    elif len(frames) > n_frames:
        idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    x = np.stack(frames).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2)  # NOTE: no horizontal flips, ever


def build_backbone(pretrained=True):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = torch.nn.Identity()  # output the 512-d pooled feature instead of 1000 classes
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--clips", default=str(ROOT / "data" / "clips.csv"))
    ap.add_argument("--out", default=str(ROOT / "features"))
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = build_backbone(not args.no_pretrained).to(device)
    out = ensure_dir(args.out)
    clip_ids = pd.read_csv(args.clips, dtype={"clip_id": str})["clip_id"].str.zfill(6)

    t0, done, missing = time.time(), 0, []
    for i, cid in enumerate(clip_ids):
        dst = out / f"{cid}.npy"
        if dst.exists():
            continue
        vid = find_video(args.videos, cid)
        x = read_clip(vid) if vid else None
        if x is None:
            missing.append(cid)
            continue
        with torch.no_grad(), torch.autocast(device_type=device, enabled=(device == "cuda")):
            feats = model(x.to(device)).float().cpu().numpy()  # [50, 512]
        np.save(dst, feats.astype(np.float16))  # float16 halves disk use, plenty of precision
        done += 1
        if done % 50 == 0:
            rate = done / (time.time() - t0)
            print(f"  {i + 1}/{len(clip_ids)}  ({rate:.1f} clips/s)")

    print(f"Extracted {done} new clips in {time.time() - t0:.0f}s -> {out}")
    if missing:
        print(f"[warn] {len(missing)} clips missing or unreadable, e.g. {missing[:5]}")


if __name__ == "__main__":
    main()
