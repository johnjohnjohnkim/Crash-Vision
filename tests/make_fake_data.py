"""Builds a tiny fake CCD (random videos + annotation file + labels) to smoke-test the pipeline."""
import random, sys
from pathlib import Path
import cv2, numpy as np

root = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
vids = root / "CarCrash" / "videos" / "Crash-1500"; vids.mkdir(parents=True, exist_ok=True)
rng = random.Random(0); lines = []
for i in range(1, n + 1):
    cid = f"{i:06d}"
    w = cv2.VideoWriter(str(vids / f"{cid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    shade = 200 if i % 2 else 50  # weak signal so models can learn something
    for f in range(50):
        img = np.random.randint(0, 60, (180, 320, 3), np.uint8); img[:, : 10 + f * 6] = shade; w.write(img)
    w.release()
    onset = rng.randint(25, 40)
    bins = ", ".join("1" if f >= onset else "0" for f in range(50))
    lines.append(f"{cid},[{bins}],{rng.randint(0,99999):06d},yt{i//2},{rng.choice(['Day','Night'])},"
                 f"{rng.choice(['Normal','Rainy','Snowy'])},{'True' if i % 7 else 'False'}")
(root / "CarCrash" / "videos" / "Crash-1500.txt").write_text("\n".join(lines) + "\n")
print(f"fake dataset at {root}")
