# Slices on val (failure test)

| Model | Slice | n | acc | f1 | ego share |
|---|---|---|---|---|---|
| m0 | timing=Day | 55 | 0.818 ± 0.000 | 0.000 ± 0.000 | 0.18 |
| m0 | timing=Night | 12 | 0.833 ± 0.000 | 0.000 ± 0.000 | 0.17 |
| m0 | weather=Normal | 49 | 0.918 ± 0.000 | 0.000 ± 0.000 | 0.08 |
| m0 | weather=Rainy | 6 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.67 |
| m0 | weather=Snowy | 12 | 0.667 ± 0.000 | 0.000 ± 0.000 | 0.33 |
| m1 | timing=Day | 55 | 0.745 ± 0.000 | 0.533 ± 0.000 | 0.18 |
| m1 | timing=Night | 12 | 0.667 ± 0.000 | 0.333 ± 0.000 | 0.17 |
| m1 | weather=Normal | 49 | 0.755 ± 0.000 | 0.333 ± 0.000 | 0.08 |
| m1 | weather=Rainy | 6 | 0.833 ± 0.000 | 0.857 ± 0.000 | 0.67 |
| m1 | weather=Snowy | 12 | 0.583 ± 0.000 | 0.545 ± 0.000 | 0.33 |
| m2_gru | timing=Day | 55 | 0.764 ± 0.030 | 0.485 ± 0.045 | 0.18 |
| m2_gru | timing=Night | 12 | 0.694 ± 0.104 | 0.373 ± 0.092 | 0.17 |
| m2_gru | weather=Normal | 49 | 0.782 ± 0.063 | 0.340 ± 0.047 | 0.08 |
| m2_gru | weather=Rainy | 6 | 0.889 ± 0.079 | 0.905 ± 0.067 | 0.67 |
| m2_gru | weather=Snowy | 12 | 0.556 ± 0.039 | 0.296 ± 0.210 | 0.33 |
| m3_rf | timing=Day | 55 | 0.818 ± 0.000 | 0.000 ± 0.000 | 0.18 |
| m3_rf | timing=Night | 12 | 0.833 ± 0.000 | 0.000 ± 0.000 | 0.17 |
| m3_rf | weather=Normal | 49 | 0.918 ± 0.000 | 0.000 ± 0.000 | 0.08 |
| m3_rf | weather=Rainy | 6 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.67 |
| m3_rf | weather=Snowy | 12 | 0.667 ± 0.000 | 0.000 ± 0.000 | 0.33 |
| m4_gbt | timing=Day | 55 | 0.836 ± 0.000 | 0.182 ± 0.000 | 0.18 |
| m4_gbt | timing=Night | 12 | 0.917 ± 0.000 | 0.667 ± 0.000 | 0.17 |
| m4_gbt | weather=Normal | 49 | 0.939 ± 0.000 | 0.400 ± 0.000 | 0.08 |
| m4_gbt | weather=Rainy | 6 | 0.500 ± 0.000 | 0.400 ± 0.000 | 0.67 |
| m4_gbt | weather=Snowy | 12 | 0.667 ± 0.000 | 0.000 ± 0.000 | 0.33 |

Small slices (n < 30) are noisy, so treat gaps there as hints, not proof. If 'ego share' differs a lot between slices, the model may be learning the slice, not the crash.
