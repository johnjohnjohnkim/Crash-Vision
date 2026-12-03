# CrashVision: annotation

Labelling dashcam crash clips (CCD / Crash-1500) by **which car is mainly at fault**:
the dashcam car (`ego`) or the other car (`other`). The dataset has no fault labels
and no bounding boxes. It only has per-frame accident flags, so we label by hand.

## Dataset used
Two teammates manually removed every clip where the dashcam car wasn't involved and
every multi-car crash. **630 clips** remain, listed in `data/video_list.txt`
(one clip ID per line). The videos themselves are not in git (`*.mp4` is ignored).
Everyone needs the same filtered `Crash-1500/` folder locally.

## What's in this branch
| File | Purpose |
|---|---|
| `tools/label_clips.py` | Keyboard labelling window (OpenCV). Runs on your laptop |
| `src/filter_clips.py` | Builds the clip table and per-person assignment files |
| `src/merge_labels.py` | Combines everyone's label CSVs into one file, reports agreement (Cohen's kappa) |
| `src/common.py` | Shared helpers, including the `Crash-1500.txt` parser |
| `visualize_anno.py` | CCD's viewer, patched to skip clips that were removed |
| `data/video_list.txt` | The 630 kept clip IDs |
| `data/labels/` | One CSV per labeller goes here |
| `docs/LABELLING.md` | How to decide ego vs other |

## How labelling works
1. Each person gets a list of clip IDs (`data/assignments/<name>.txt`).
2. Run: `python tools/label_clips.py --name <you> --videos /path/to/Crash-1500`
3. Keys: `1` ego at fault, `2` other at fault, `3` unclear, `4` exclude,
   `space` pause, `r` replay, `s` slow motion, `b` back one clip, `q` save and quit.
4. Every decision is saved straight to `data/labels/<name>.csv`. You can quit and resume;
   finished clips are skipped.
5. When done, commit and push **only your own** `data/labels/<name>.csv`.
   One file per person means git never has merge conflicts.

## Merging (one person, after everyone is done)
`python src/merge_labels.py --version v1` writes `data/labels_v1.csv`.
About 10% of clips are given to two people. If they disagree, the clip becomes `unclear`.
Never overwrite a merged file. New labels get a new version (`v2`).

## Syncing
Nothing syncs live. Labels live on your laptop until you commit and push them.

## Assignments (already generated)
Labellers: **john, ethan, james**. `data/assignments/<name>.txt` has 231 clips each
(630 clips split three ways, plus 63 clips double-labelled for the agreement check).
Regenerate with:
`python src/filter_clips.py --data-root videos --clip-list data/video_list.txt --labellers john ethan james --overlap 0.1`
Don't regenerate after labelling starts. It would change who gets which clips.
`data/clips.csv` holds the clip metadata (YouTube ID, day/night, weather, crash onset frame).

## Known gaps
- Run scripts from the repo root so `src/` imports resolve.
