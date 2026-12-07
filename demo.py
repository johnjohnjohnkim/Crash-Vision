"""CrashVision demo: watch a dashcam clip and say who is probably at fault.

    python demo.py --clip 000446                    # a CCD clip by ID (finds ./videos/Crash-1500)
    python demo.py --video my_clip.mp4              # any dashcam video
    python demo.py --sample val                     # a random clip from the validation split
    python demo.py --clip 000446 --out demo.mp4     # also write the video with a verdict banner
    python demo.py --clip 000446 --show             # play it in a window (q to close)

Needs models/m2_gru_demo.pt (python src/save_model.py) and the video file.
Decision-support prototype only: not a legal fault determination.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import pandas as pd
import torch

from extract_features import build_backbone, read_clip
from models import GRUClassifier
from run_all import find_videos


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = GRUClassifier(hidden=ck["hidden"], dropout=ck["dropout"], bidirectional=ck["bidirectional"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


@torch.no_grad()
def predict(video, model, temperature):
    """P(dashcam car at fault) for one video file, temperature-scaled."""
    x = read_clip(video)
    if x is None:
        raise SystemExit(f"Could not decode {video}")
    feats = build_backbone()(x).unsqueeze(0)            # [1, 50, 512]
    logit = model(feats).item()
    return float(torch.sigmoid(torch.tensor(logit / temperature)))


def write_video(src, dst, lines, color):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    scale = w / 960
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cv2.rectangle(f, (0, 0), (w, int(34 * scale * len(lines) + 12 * scale)), (0, 0, 0), -1)
        for i, text in enumerate(lines):
            cv2.putText(f, text, (int(12 * scale), int(30 * scale * (i + 1))), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * scale, color if i == 0 else (255, 255, 255), max(1, int(2 * scale)))
        out.write(f)
    cap.release(); out.release()


def show_video(src, lines, color):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    while True:
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        for i, text in enumerate(lines):
            cv2.putText(f, text, (12, 30 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        color if i == 0 else (255, 255, 255), 2)
        cv2.imshow("CrashVision", f)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clip", help="CCD clip ID, e.g. 000446")
    g.add_argument("--video", help="path to any dashcam video")
    g.add_argument("--sample", choices=["val"], help="random clip from the validation split")
    ap.add_argument("--model", default=str(ROOT / "models" / "m2_gru_demo.pt"))
    ap.add_argument("--videos", help="folder with the CCD videos (auto-detected)")
    ap.add_argument("--uncertain-below", type=float, default=0.65,
                    help="confidence under this is reported as 'uncertain, needs human review'")
    ap.add_argument("--out", help="write an mp4 with the verdict drawn on it")
    ap.add_argument("--show", action="store_true", help="play the clip in a window")
    args = ap.parse_args()

    if not Path(args.model).exists():
        raise SystemExit(f"{args.model} not found. Create it with: python src/save_model.py")
    model, ck = load_model(args.model)

    clip_id, video = None, None
    if args.video:
        video = Path(args.video)
    else:
        if args.sample:
            sp = pd.read_csv(ROOT / "splits" / "split_v1.csv", dtype=str)
            clip_id = random.choice(sp[sp.split == args.sample].clip_id.tolist())
        else:
            clip_id = args.clip.zfill(6)
        folder = find_videos(args.videos)
        video = folder / f"{clip_id}.mp4" if folder else None
    if video is None or not video.exists():
        raise SystemExit("Video not found. Pass --video PATH or --videos FOLDER.")

    p = predict(video, model, ck["temperature"])
    pred, conf = ("EGO (dashcam car)", p) if p >= 0.5 else ("OTHER car", 1 - p)
    uncertain = conf < args.uncertain_below
    headline = "UNCERTAIN, needs human review" if uncertain else f"{pred} at fault"
    lines = [headline, f"Lean: {pred} ({conf:.0%} confident, P(ego)={p:.2f})",
             "Prototype decision support, not a legal ruling"]
    color = (0, 200, 255) if uncertain else ((60, 60, 255) if p >= 0.5 else (60, 200, 60))  # BGR

    print("\n" + "=" * 56)
    print(f"Clip: {video.name}")
    print(f"Verdict: {headline}")
    print(f"Model lean: {pred}, {conf:.0%} confident (P(ego at fault) = {p:.2f})")
    if clip_id:
        sp = pd.read_csv(ROOT / "splits" / "split_v1.csv", dtype=str)
        lb = pd.read_csv(ROOT / "data" / "labels_v1.csv", dtype=str)
        s = sp.loc[sp.clip_id == clip_id, "split"]
        l = lb.loc[lb.clip_id == clip_id, "label"]
        if len(l):
            print(f"Human label: {l.iloc[0]}   (this clip is in the '{s.iloc[0] if len(s) else '?'}' split)")
            if len(s) and s.iloc[0] == "train":
                print("  note: the model was trained on this clip, so it is not an honest test.")
            if len(s) and s.iloc[0] == "test":
                print("  note: this is a TEST clip. Only demo test clips after the final run is done.")
    print("Prototype decision support, not a legal fault determination.")
    print("=" * 56)

    if args.out:
        write_video(video, args.out, lines, color)
        print(f"wrote {args.out}")
    if args.show:
        show_video(video, lines, color)


if __name__ == "__main__":
    main()
