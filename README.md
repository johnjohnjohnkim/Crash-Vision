# Crash-Vision
Predicting who's at fault in two-car crashes from dashcam video: the dashcam car (`ego`) or the other car (`other`). CS3346 group project.

## CNN + GRU baseline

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
