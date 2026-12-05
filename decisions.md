# Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-28 | Only crashes involving the dashcam car (CCD `egoinvolve=True`) | Matches the proposal's output (dashcam car vs other car) |
| 2026-11-28 | Train on Kaggle Notebooks (free GPU), not a paid cloud | Dataset is already on Kaggle; feature extraction is a one-off job of minutes |
| 2026-11-28 | Frozen ResNet-18 features + GRU as the main model | Few hundred labelled clips is far too few to train a CNN from scratch |
| 2026-11-28 | Labeller disagreement -> 'unclear' (not trained on) | Don't teach the model labels we can't agree on |
| 2026-11-28 | Split grouped by YouTube video ID | Stops clips from the same source video leaking across train/test |
| 2026-11-28 | No horizontal flips | Mirroring swaps the driving side, which can flip who's at fault |
