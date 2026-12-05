# Report materials

Everything needed to write the CS3346A final report, in one place. These are **copies**; the originals live in
`data/`, `results/`, `configs/`. Refresh after the final run with `python tools/collect_report_materials.py`.

> **Status:** all numbers here are from the **validation** set. The locked **test** set has not been scored yet.
> After `python run_all.py --final`, re-run the collector and replace validation numbers with test numbers
> in the report (and regenerate the PDF summary).

## Start here
`CrashVision_Project_Summary.pdf` is a 5-page narrative of the whole project: data, methods, implementation, results,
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
| Error analysis | `results/worst_mistakes.csv` (**fill the `what_it_missed` column by watching those 10 clips**) |
| Limitations | summary PDF sections 7 and 8 |
| Reproducibility appendix | `environment.txt`, `reproducibility/requirements.txt`, `reproducibility/configs/`, `data/split_v1.csv`, `results/experiment_log.csv`, `reproducibility/decisions.md` |

## Key facts to quote
- 630 clips, 577 trainable (103 ego, 474 other), 50 unclear, 3 exclude. About 82% of clear clips are "other at fault".
- Split: 396 train / 67 val / 114 test; stratified, grouped by YouTube video, 0 videos shared between train and test.
- Models: m0 majority, m1 logistic regression on mean features, m2 GRU (main), m3 random forest, m4 gradient boosting.
  Frozen ImageNet ResNet-18 features, 50 frames per clip, 3 seeds each.
- Validation macro-F1: m0 0.45, m1 0.66, m2_gru 0.65, m3 0.45, m4 0.60. Success criterion (+15 points over baseline and F1 0.75): **not met** on validation.
- Learning curve: validation still rising with more data, but a large train/val gap (training 0.85 to 1.00 vs about 0.65) also points to feature and label limits.

## Honest limitations to state
- One labeller per clip: no inter-annotator agreement (no Cohen's kappa).
- Only 12 ego clips in validation and 20 in test, so metrics are noisy; slice results (n of 6 to 12) are hints, not evidence.
- Whole-frame ResNet features only: no object detection, tracking or bounding boxes (CCD has none).
- Audio was not used (the proposal's fallback plan allows dropping it).
- The GRU also uses validation for early stopping, so its validation score is slightly optimistic.

## Rules we followed
Test set untouched until the single `--final` run; split generated once and committed; no horizontal flips; labels versioned (`labels_v1`).
