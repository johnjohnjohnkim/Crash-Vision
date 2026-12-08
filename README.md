# CrashVision AI

Predicts who is mainly at fault in a crash involving the dashcam car, from a 5-second CCD clip.
CS3346A Group 2.

## Contributors & Development

Programmed by **John Kim, James Lee, Ethan Liu, Carmen Choi, and Jade Liu** using pair programming, with much of the core development completed on John's computer during weekly in-person meetings.

## The pipeline in one picture

```
Crash-1500.txt ──► filter_clips.py ──► data/clips.csv + data/assignments/<name>.txt
                                              │                    │
                                              ▼                    ▼
       videos ──► extract_features.py   (GPU, once)        tools/label_clips.py  (everyone, laptops)
                         │                                         │
                         ▼                                         ▼
               features/<clip>.npy  [50 x 512]            data/labels/<name>.csv
                         │                                         │
                         │                          merge_labels.py ──► data/labels_v1.csv
                         │                          make_splits.py  ──► splits/split_v1.csv  (lock!)
                         ▼                                         │
                    train.py --config configs/m{0,1,2}.yaml ◄──────┘
                         │
                         ▼
          results/preds/*.csv + results/experiment_log.csv
                         │
                         ▼
     evaluate.py ──► results/report/ (tables, slices, confusion, coverage, calibration, mistakes)
```

## Quick start

**Kaggle (GPU, for feature extraction):** open `notebooks/kaggle_run.ipynb` on Kaggle and follow the cells.

**Labelling (your laptop):**
```bash
pip install opencv-python pandas
# download the CCD dataset from Kaggle and unzip it, then:
python tools/label_clips.py --name jade --videos ~/Downloads/CarCrash/videos/Crash-1500
```
Keys: `1` dashcam car at fault, `2` other car at fault, `3` unclear, `4` exclude, `r` replay,
`s` slow motion, `b` back, `q` quit. Progress saves after every clip. Commit `data/labels/<name>.csv` when done.

**Training (anywhere, CPU is fine once features exist):**
```bash
pip install -r requirements.txt
export FEATURES_DIR=/path/to/features        # unzip features.zip from the Kaggle output
python src/merge_labels.py --version v1      # one person, once all label files are in
python src/make_splits.py                    # one person, ONCE. Commit the result.
python src/train.py --config configs/m0.yaml
python src/train.py --config configs/m1.yaml
python src/train.py --config configs/m2_gru.yaml
python src/evaluate.py --runs m0 m1 m2_gru --main m2_gru --split val
```
When tuning is finished, rerun each `train.py` with `--final` and evaluate with `--split test`.

## Demo

```bash
python src/save_model.py                          # once: trains m2_gru on the train split -> models/m2_gru_demo.pt
python demo.py --sample val --out demo.mp4        # random validation clip, writes a video with the verdict on it
python demo.py --clip 000446 --show               # a specific clip, plays in a window (q to quit)
python demo.py --video my_dashcam.mp4             # any dashcam video
```
It prints who the model leans towards, a temperature-calibrated confidence, and "uncertain, needs human review" below 65%.
For a CCD clip it also shows the human label and which split the clip is in. Demo on **val** clips, or on **test** clips only
after the final run; train clips are not an honest example. Decision-support prototype, not a legal fault determination.

## Labelling guide (agree on this before anyone starts)

Watch the whole clip (press `s` for slow motion on the last 2 seconds, where the crash is).
Ask: **whose move made the crash happen?**

| Pick | When |
|---|---|
| `ego` (1) | Dashcam car rear-ends someone, runs a red/stop, turns across oncoming traffic, drifts or changes lanes into another car, is clearly speeding into a hazard |
| `other` (2) | Other car rear-ends or sideswipes the dashcam car, cuts in front with no room, runs a red/stop, pulls out of a side road or driveway into the dashcam car |
| `unclear` (3) | You genuinely can't tell, it's about 50/50, or the key moment is off-screen |
| `exclude` (4) | 3+ vehicles, dashcam car not actually hit, not a crash, or the crash is with a pedestrian, cyclist or object only |

Don't overthink it: if it takes more than ~30 seconds, it's `unclear`.

## Rules that keep results honest
- Never look at test scores while tuning. `--final` is for the last run only.
- Never edit `splits/split_v1.csv` after it's committed.
- No horizontal flips (mirroring changes which side of the road traffic drives on).
- New labels → new version (`labels_v2.csv`), never overwrite `labels_v1.csv`.

## Alternative baseline: Ethan's CNN + GRU (`src/train_cnn_gru.py`)

A standalone script (12 frames/clip, its own random grouped split). Useful as an independent cross-check of `m2_gru`;
its split differs from `splits/split_v1.csv`, so don't compare its numbers directly with the main results.

From the repository root (skip the first command if `.venv` already exists):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-cnn-gru.txt
.\.venv\Scripts\python.exe src/train_cnn_gru.py --labels data/labels/ethan.csv
```

The script handles preprocessing: sample 12 frames per clip, resize to 224 x 224,
and normalize. A frozen pretrained ResNet-18 encodes the frames; a GRU learns
their sequence to predict `ego` or `other`. Training defaults to 15 epochs on
CPU or available CUDA. The first run downloads CNN weights (~45 MB).

Videos go in `Crash-1500/` (override with `--videos`). A labeller or merged CSV
provides fault labels; `unclear` and `exclude` are skipped. Source IDs in
`data/clips.csv` keep related clips together across train/validation/test splits.
Training uses class weights; validation macro-F1 selects the best model.

`results/cnn_gru/` saves the model, split IDs, test metrics, majority-class baseline,
and predictions with uncalibrated probabilities (`0=ego`, `1=other`). Results and
videos are ignored by Git. Use a new `--out results/cnn_gru_run2` for another run.
