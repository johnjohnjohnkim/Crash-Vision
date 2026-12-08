# Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-28 | Only crashes involving the dashcam car (CCD `egoinvolve=True`) | Matches the proposal's output (dashcam car vs other car) |
| 2026-11-28 | Train on Kaggle Notebooks (free GPU), not a paid cloud | Dataset is already on Kaggle; feature extraction is a one-off job of minutes |
| 2026-11-28 | Frozen ResNet-18 features + GRU as the main model | Few hundred labelled clips is far too few to train a CNN from scratch |
| 2026-11-28 | Labeller disagreement -> 'unclear' (not trained on) | Don't teach the model labels we can't agree on |
| 2026-11-28 | Split grouped by YouTube video ID | Stops clips from the same source video leaking across train/test |
| 2026-11-28 | No horizontal flips | Mirroring swaps the driving side, which can flip who's at fault |
| 2026-12-05 | Add m3 (random forest) and m4 (gradient-boosted trees) on a per-clip summary of the same ResNet-18 features (mean, last 2 s, spread, motion) | Decision-tree ensembles from the course; tests whether the order of events (m2 GRU) matters versus a summary of the frames |
| 2026-12-05 | Fix split v1 (396 train / 67 val / 114 test) and lock it | Same test clips for every model; created after all three label files were complete |
| 2026-12-07 | Drop audio | None of 30 sampled CCD clips has an audio track; proposal fallback plan allows it |
| 2026-12-07 | Score the test set once with all configs frozen | Honest final evaluation; result: all models near chance, success criterion not met |
