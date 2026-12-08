# Dataset statistics (for the Data section)

Clips in study: 630. Source: CCD (Kaggle), two-car crashes involving the dashcam car, filtered by hand.

## Labels by labeller

| labeller | ego | exclude | other | unclear | All |
|---|---|---|---|---|---|
| ethan | 35 | 3 | 151 | 21 | 210 |
| james | 41 | 0 | 152 | 17 | 210 |
| john | 27 | 0 | 171 | 12 | 210 |
| All | 103 | 3 | 474 | 50 | 630 |

## Labels by split (unclear clips have their own split)

| split | ego | other | unclear | All |
|---|---|---|---|---|
| test | 20 | 94 | 0 | 114 |
| train | 71 | 325 | 0 | 396 |
| unclear | 0 | 0 | 50 | 50 |
| val | 12 | 55 | 0 | 67 |
| All | 103 | 474 | 50 | 627 |

## Trainable clips (ego/other) by timing and weather

**timing**

| timing | ego | other | ego share |
|---|---|---|---|
| Day | 88 | 417 | 0.17 |
| Night | 15 | 57 | 0.21 |

**weather**

| weather | ego | other | ego share |
|---|---|---|---|
| Normal | 69 | 350 | 0.16 |
| Rainy | 8 | 39 | 0.17 |
| Snowy | 26 | 85 | 0.23 |

Distinct source YouTube videos among trainable clips: 128
