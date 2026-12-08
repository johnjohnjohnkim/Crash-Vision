# Slices on test (failure test)

| Model | Slice | n | acc | f1 | ego share |
|---|---|---|---|---|---|
| m0 | timing=Day | 98 | 0.827 ± 0.000 | 0.000 ± 0.000 | 0.17 |
| m0 | timing=Night | 16 | 0.812 ± 0.000 | 0.000 ± 0.000 | 0.19 |
| m0 | weather=Normal | 88 | 0.818 ± 0.000 | 0.000 ± 0.000 | 0.18 |
| m0 | weather=Rainy | 13 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 |
| m0 | weather=Snowy | 13 | 0.692 ± 0.000 | 0.000 ± 0.000 | 0.31 |
| m1 | timing=Day | 98 | 0.745 ± 0.000 | 0.000 ± 0.000 | 0.17 |
| m1 | timing=Night | 16 | 0.875 ± 0.000 | 0.667 ± 0.000 | 0.19 |
| m1 | weather=Normal | 88 | 0.750 ± 0.000 | 0.083 ± 0.000 | 0.18 |
| m1 | weather=Rainy | 13 | 0.923 ± 0.000 | 0.000 ± 0.000 | 0.00 |
| m1 | weather=Snowy | 13 | 0.692 ± 0.000 | 0.333 ± 0.000 | 0.31 |
| m2_gru | timing=Day | 98 | 0.745 ± 0.036 | 0.150 ± 0.042 | 0.17 |
| m2_gru | timing=Night | 16 | 0.688 ± 0.051 | 0.395 ± 0.088 | 0.19 |
| m2_gru | weather=Normal | 88 | 0.739 ± 0.028 | 0.204 ± 0.039 | 0.18 |
| m2_gru | weather=Rainy | 13 | 0.897 ± 0.145 | 0.000 ± 0.000 | 0.00 |
| m2_gru | weather=Snowy | 13 | 0.564 ± 0.096 | 0.269 ± 0.047 | 0.31 |
| m3_rf | timing=Day | 98 | 0.827 ± 0.000 | 0.000 ± 0.000 | 0.17 |
| m3_rf | timing=Night | 16 | 0.812 ± 0.000 | 0.000 ± 0.000 | 0.19 |
| m3_rf | weather=Normal | 88 | 0.818 ± 0.000 | 0.000 ± 0.000 | 0.18 |
| m3_rf | weather=Rainy | 13 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 |
| m3_rf | weather=Snowy | 13 | 0.692 ± 0.000 | 0.000 ± 0.000 | 0.31 |
| m4_gbt | timing=Day | 98 | 0.827 ± 0.000 | 0.105 ± 0.000 | 0.17 |
| m4_gbt | timing=Night | 16 | 0.750 ± 0.000 | 0.000 ± 0.000 | 0.19 |
| m4_gbt | weather=Normal | 88 | 0.818 ± 0.000 | 0.111 ± 0.000 | 0.18 |
| m4_gbt | weather=Rainy | 13 | 0.923 ± 0.000 | 0.000 ± 0.000 | 0.00 |
| m4_gbt | weather=Snowy | 13 | 0.692 ± 0.000 | 0.000 ± 0.000 | 0.31 |

Small slices (n < 30) are noisy, so treat gaps there as hints, not proof. If 'ego share' differs a lot between slices, the model may be learning the slice, not the crash.
