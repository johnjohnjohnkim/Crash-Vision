# Labelling guide

**Labelling (your laptop):**
```bash
pip install opencv-python pandas
# download the CCD dataset from Kaggle and unzip it, then:
python tools/label_clips.py --name jade --videos ~/Downloads/CarCrash/videos/Crash-1500
```
Keys: `1` dashcam car at fault, `2` other car at fault, `3` unclear, `4` exclude, `r` replay,
`s` slow motion, `b` back, `q` quit. Progress saves after every clip. Commit `data/labels/<name>.csv` when done.

## Guide

Watch the whole clip (press `s` for slow motion on the last 2 seconds, where the crash is).
Ask: **whose move made the crash happen?**

| Pick | When |
|---|---|
| `ego` (1) | Dashcam car rear-ends someone, runs a red/stop, turns across oncoming traffic, drifts or changes lanes into another car, is clearly speeding into a hazard |
| `other` (2) | Other car rear-ends or sideswipes the dashcam car, cuts in front with no room, runs a red/stop, pulls out of a side road or driveway into the dashcam car |
| `unclear` (3) | You genuinely can't tell, it's about 50/50, or the key moment is off-screen |
| `exclude` (4) | 3+ vehicles, dashcam car not actually hit, not a crash, or the crash is with a pedestrian, cyclist or object only |

Don't overthink it: if it takes more than ~30 seconds, it's `unclear`.
