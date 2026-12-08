"""Fast keyboard labeller. Runs on your own laptop (needs a screen).

Usage:
    pip install opencv-python pandas
    python tools/label_clips.py --name john --videos /path/to/Crash-1500

Keys (click the video window first so it has focus):
    1 / e   dashcam (ego) car mainly at fault
    2 / o   other car mainly at fault
    3 / u   unclear or shared fault
    4 / x   exclude (3+ vehicles, not a real crash, ego car not actually in it)
    space   pause / play          r   replay from start
    s       toggle slow motion    b   go back one clip (to fix a label)
    q       save and quit

Every label is saved immediately to data/labels/<name>.csv, so you can quit and
resume any time. Clips you already labelled are skipped.
"""
import argparse
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    ord("1"): "ego", ord("e"): "ego",
    ord("2"): "other", ord("o"): "other",
    ord("3"): "unclear", ord("u"): "unclear",
    ord("4"): "exclude", ord("x"): "exclude",
}
FIELDS = ["clip_id", "label", "labeller"]


def load_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        scale = 960 / w
        frames.append(cv2.resize(f, (960, int(h * scale))))
    cap.release()
    return frames


def save(out_path, labels, name):
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for cid, lab in labels.items():
            w.writerow({"clip_id": cid, "label": lab, "labeller": name})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--videos", required=True, help="folder with 000001.mp4 ...")
    ap.add_argument("--assignment", help="defaults to data/assignments/<name>.txt")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()

    assign = Path(args.assignment or ROOT / "data" / "assignments" / f"{args.name}.txt")
    clip_ids = [l.strip() for l in assign.read_text().splitlines() if l.strip()]
    out_dir = ROOT / "data" / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.csv"

    labels = {}
    if out_path.exists():
        with open(out_path) as f:
            for row in csv.DictReader(f):
                labels[row["clip_id"]] = row["label"]

    todo = [c for c in clip_ids if c not in labels]
    print(f"{len(labels)} done, {len(todo)} to go")
    history = []  # clip ids labelled this session, for "back"
    i = 0
    slow = False
    win = "CrashVision labeller"
    cv2.namedWindow(win)

    while i < len(todo):
        cid = todo[i]
        vid = next((Path(args.videos) / f"{cid}{e}" for e in (".mp4", ".avi")
                    if (Path(args.videos) / f"{cid}{e}").exists()), None)
        if vid is None:
            print(f"[skip] video for {cid} not found")
            i += 1
            continue
        frames = load_frames(vid)
        if not frames:
            print(f"[skip] could not read {vid}")
            i += 1
            continue

        f_idx, paused, decided = 0, False, None
        while decided is None:
            frame = frames[min(f_idx, len(frames) - 1)].copy()
            done = len(labels)
            total = len(clip_ids)
            hud = f"{cid}  |  {done}/{total} labelled  |  1 ego  2 other  3 unclear  4 exclude  |  r replay  s slow  b back  q quit"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(frame, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            bar = int(frame.shape[1] * f_idx / max(len(frames) - 1, 1))
            cv2.rectangle(frame, (0, frame.shape[0] - 6), (bar, frame.shape[0]), (0, 200, 255), -1)
            cv2.imshow(win, frame)

            delay = int(1000 / args.fps * (3 if slow else 1))
            k = cv2.waitKey(delay) & 0xFF
            if k in KEYS:
                decided = KEYS[k]
            elif k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                f_idx, paused = 0, False
                continue
            elif k == ord("s"):
                slow = not slow
            elif k == ord("b") and history:
                prev = history.pop()
                labels.pop(prev, None)
                save(out_path, labels, args.name)
                todo.insert(i, prev)
                decided = "__back__"
            elif k == ord("q"):
                save(out_path, labels, args.name)
                cv2.destroyAllWindows()
                print(f"Saved {len(labels)} labels to {out_path}")
                return
            if not paused and f_idx < len(frames) - 1:
                f_idx += 1
            # hold the last frame so the impact stays visible until you decide

        if decided == "__back__":
            continue
        labels[cid] = decided
        history.append(cid)
        save(out_path, labels, args.name)
        i += 1

    cv2.destroyAllWindows()
    print(f"All done! {len(labels)} labels saved to {out_path}")


if __name__ == "__main__":
    main()
