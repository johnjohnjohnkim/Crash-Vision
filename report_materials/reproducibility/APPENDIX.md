# Reproducibility appendix (draft: paste into the report)

**Code:** private GitHub repository `johnjohnjohnkim/Crash-Vision`, branch `pipeline`. The exact commit used for the final
numbers is recorded in `environment.txt` (and in the `commit` column of `results/experiment_log.csv`).

**Environment:** Python 3.11, PyTorch, torchvision, OpenCV, scikit-learn, pandas, NumPy (exact versions in `environment.txt`;
minimum versions pinned in `requirements.txt`). Runs were done on a Mac CPU; the code also uses a CUDA GPU if present.

**Data:** Car Crash Dataset (CCD), https://www.kaggle.com/datasets/asefjamilajwad/car-crash-dataset-ccd (MIT license).
630 two-car, dashcam-involved clips, listed in `data/video_list.txt`. Videos are not in the repository.
Fault labels were created by the team (`data/labels/*.csv`, merged in `data/labels_v1.csv`) using the guide in `LABELLING.md`.

**Split:** `data/split_v1.csv`, generated once with seed 0 (stratified by label, grouped by source YouTube video) and committed.
396 train / 67 validation / 114 test, plus 50 'unclear' clips used only for a confidence check.

**Models and settings:** `configs/*.yaml` (m0 majority class, m1 logistic regression, m2 GRU, m3 random forest, m4 gradient boosting).
Frozen ImageNet ResNet-18 features, 50 frames per clip. Seeds 0, 1, 2 for every model.

**Run log:** every run appends its settings, date, commit and metrics to `results/experiment_log.csv`.
Design decisions with dates: `decisions.md`.

**To reproduce everything** (needs the CCD videos in `videos/Crash-1500/`):
```
pip install -r requirements.txt
python run_all.py --final      # merge labels, split, features, train all models, validation + test reports
python -m unittest discover -s tests    # smoke tests
python demo.py --sample val --out demo.mp4
```
Feature extraction takes about 12 minutes on a laptop CPU; everything after it takes a few minutes.

**Test-set discipline:** the test split was scored once, after all configs were frozen. No settings were changed after
seeing test results.

**Known limitations of the record:** the experiment log contains the validation-only runs and the final runs (validation and test
rows both appear for the final runs); runs made on a scratch copy during development are not in the log.
