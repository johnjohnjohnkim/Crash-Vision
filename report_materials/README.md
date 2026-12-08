# Report materials

Everything needed to write the CS3346A final report, in one place. These are **copies**; the originals live in
`data/`, `results/`, `configs/`. Refresh after the final run with `python tools/collect_report_materials.py`.

> **Status (Dec 7):** the locked test set was scored **once** (`--final`). The headline result is negative: all models are
> close to chance on test, and the success criterion is **not met**. Validation numbers were optimistic. Use the TEST numbers
> in the report. `results/summary.md` and `results/slices.md` are the test versions.

## Start here
`CrashVision_Project_Summary.pdf` is a 7-page narrative of the whole project: data, methods, implementation, results,
what worked, challenges, what is left.

## Where each report section gets its content

| Report section | Use these files |
|---|---|
| Problem and scope | proposal (in repo root) |
| Data and annotation | `dataset_stats.md`, `data/labels_v1.csv`, `data/assignments/`, `reproducibility/LABELLING.md` |
| Methods (models, split, metrics) | summary PDF section 3, `reproducibility/configs/`, `reproducibility/decisions.md` |
| Results | `results/summary.md` (main table, success check), `results/confusion.png` |
| Failure test (day/night, weather) | `results/slices.md` |
| Confidence and calibration | `results/reliability.png`, `results/coverage.png` |
| Is it the data? | `results/learning_curve.md`, `results/learning_curve.png`, `results/learning_curve.csv` |
| Error analysis | `error_analysis/` (contact sheet) and `results/worst_mistakes.csv` (notes are DRAFTS: **verify by watching the 10 clips**) |
| Limitations | summary PDF sections 8 and 9 |
| Reproducibility appendix | `reproducibility/APPENDIX.md` (draft), `environment.txt`, `reproducibility/requirements.txt`, `reproducibility/configs/`, `data/split_v1.csv`, `results/experiment_log.csv`, `reproducibility/decisions.md` |

## Key facts to quote
- 630 clips, 577 trainable (103 ego, 474 other), 50 unclear, 3 exclude. About 82% of clear clips are "other at fault".
- Split: 396 train / 67 val / 114 test; stratified, grouped by YouTube video, 0 videos shared between train and test.
- Models: m0 majority, m1 logistic regression on mean features, m2 GRU (main), m3 random forest, m4 gradient boosting.
  Frozen ImageNet ResNet-18 features, 50 frames per clip, 3 seeds each.
- **Test** (n = 114, 20 ego): accuracy / macro-F1: m0 0.825 / 0.452, m1 0.763 / 0.496, m2_gru 0.737 / 0.525, m3 0.825 / 0.452, m4 0.816 / 0.492.
  m2_gru finds 20% of ego clips; test AUC 0.50 to 0.58. Success criterion (+15 points over baseline and F1 0.75): **not met**
  (m2_gru is 8.8 points below the baseline in accuracy, F1 0.21).
- Validation macro-F1 was about 0.65 for m1 and m2, which did not hold on test (12 ego clips in validation was too few to trust).
- Learning curve: validation still rising with more data, but a large train/val gap (training 0.85 to 1.00 vs about 0.65) also points to feature and label limits.

## Honest limitations to state
- One labeller per clip: no inter-annotator agreement (no Cohen's kappa).
- Only 12 ego clips in validation and 20 in test, so metrics are noisy; slice results (n of 6 to 12) are hints, not evidence.
- Whole-frame ResNet features only: no object detection, tracking or bounding boxes (CCD has none).
- Audio was not used: none of 30 sampled clips has an audio track (header check), and the proposal's fallback plan allows dropping it.
- Some test mistakes look like motorcycle/scooter cameras, which may be out of scope.
- The GRU also uses validation for early stopping, so its validation score is slightly optimistic.

## Rules we followed
Test set scored once, after configs were frozen; split generated once and committed; no horizontal flips; labels versioned (`labels_v1`).
