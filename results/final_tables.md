# Final results (50 test runs per row, seeds 1000-1049)

## Table 1. Whole-run position RMSE [m], mean ± std

| condition | case | fixed | d1 | d2 | d2_pure |
|---|---|---|---|---|---|
| default | none | 1.31 ± 0.26 | 1.42 ± 0.29 | 1.49 ± 0.32 | 1.49 ± 0.32 |
| default | bias | 6.03 ± 0.47 | 3.49 ± 0.63 | 3.38 ± 0.84 | 3.38 ± 0.84 |
| default | stuck | 13.81 ± 2.32 | 5.69 ± 0.53 | 6.21 ± 0.59 | 10.27 ± 3.31 |
| default | missing | 4.22 ± 0.56 | 4.09 ± 0.54 | 4.11 ± 0.52 | 4.11 ± 0.52 |
| bias_rate_0.001 | bias | 3.26 ± 0.46 | 2.78 ± 0.46 | 2.6 ± 0.55 | 2.6 ± 0.55 |
| bias_rate_0.005 | bias | 14.64 ± 0.47 | 5.84 ± 0.65 | 7.61 ± 0.42 | 7.61 ± 0.42 |
| onset_300 | bias | 5.9 ± 0.41 | 3.81 ± 0.65 | 5.49 ± 0.5 | 5.49 ± 0.5 |
| onset_300 | stuck | 3.38 ± 1.24 | 2.1 ± 0.49 | 2.13 ± 0.48 | 2.86 ± 0.77 |
| onset_300 | missing | 1.99 ± 0.43 | 2.06 ± 0.43 | 2.08 ± 0.44 | 2.08 ± 0.44 |
| duration_60 | bias | 2.01 ± 0.42 | 2.11 ± 0.53 | 2.08 ± 0.48 | 2.08 ± 0.48 |
| duration_60 | stuck | 2.16 ± 0.9 | 1.83 ± 0.52 | 1.94 ± 0.55 | 2.36 ± 0.94 |
| duration_60 | missing | 1.72 ± 0.35 | 1.8 ± 0.37 | 1.85 ± 0.32 | 1.85 ± 0.32 |

## Table 2. Detection: fraction of runs detected, median delay [s], false-alarm rate, after-fault flag rate

| condition | case | detected d1 | detected d2 | delay_med d1 | delay_med d2 | fa_rate d1 | fa_rate d2 | after_fa d1 | after_fa d2 |
|---|---|---|---|---|---|---|---|---|---|
| default | none | nan | nan | nan | nan | 0.013 | 0.011 | nan | nan |
| default | bias | 0.96 | 0.98 | 90.0 | 97.0 | 0.4 | 0.068 | 0.578 | 0.095 |
| default | stuck | 1.0 | 1.0 | 1.0 | 1.0 | 0.673 | 0.128 | 0.976 | 0.182 |
| default | missing | 1.0 | 1.0 | 0.0 | 0.0 | 0.084 | 0.035 | 0.12 | 0.046 |
| bias_rate_0.001 | bias | 0.86 | 0.64 | 96.5 | 101.5 | 0.112 | 0.033 | 0.16 | 0.043 |
| bias_rate_0.005 | bias | 1.0 | 1.0 | 60.0 | 96.0 | 0.682 | 0.128 | 0.989 | 0.182 |
| onset_300 | bias | 0.72 | 0.06 | 90.0 | 76.0 | 0.342 | 0.111 | 0.89 | 0.266 |
| onset_300 | stuck | 1.0 | 1.0 | 1.0 | 1.0 | 0.113 | 0.046 | 0.281 | 0.094 |
| onset_300 | missing | 1.0 | 1.0 | 0.0 | 0.0 | 0.012 | 0.015 | 0.013 | 0.01 |
| duration_60 | bias | 0.04 | 0.02 | 7.5 | 21.0 | 0.029 | 0.021 | 0.038 | 0.025 |
| duration_60 | stuck | 1.0 | 1.0 | 1.0 | 1.0 | 0.038 | 0.024 | 0.05 | 0.03 |
| duration_60 | missing | 1.0 | 1.0 | 0.0 | 0.0 | 0.012 | 0.013 | 0.015 | 0.014 |

## Table 3. Paired Wilcoxon signed-rank tests on whole-run RMSE (wins = runs where the first method is better; negative median diff = first method better)

| condition | case | pair | wins | n | median_diff_m | p_value |
|---|---|---|---|---|---|---|
| default | none | d1 vs fixed | 12 | 50 | 0.042 | < 0.0001 |
| default | none | d2 vs fixed | 7 | 50 | 0.07 | < 0.0001 |
| default | none | d2 vs d1 | 22 | 50 | 0.008 | 0.1256 |
| default | bias | d1 vs fixed | 50 | 50 | -2.693 | < 0.0001 |
| default | bias | d2 vs fixed | 50 | 50 | -2.902 | < 0.0001 |
| default | bias | d2 vs d1 | 31 | 50 | -0.131 | 0.2374 |
| default | stuck | d1 vs fixed | 50 | 50 | -8.042 | < 0.0001 |
| default | stuck | d2 vs fixed | 50 | 50 | -7.702 | < 0.0001 |
| default | stuck | d2 vs d1 | 0 | 50 | 0.562 | < 0.0001 |
| default | missing | d1 vs fixed | 35 | 50 | -0.101 | 0.0022 |
| default | missing | d2 vs fixed | 30 | 50 | -0.097 | 0.0145 |
| default | missing | d2 vs d1 | 15 | 50 | 0.049 | 0.0032 |
| bias_rate_0.001 | bias | d1 vs fixed | 47 | 50 | -0.442 | < 0.0001 |
| bias_rate_0.001 | bias | d2 vs fixed | 46 | 50 | -0.582 | < 0.0001 |
| bias_rate_0.001 | bias | d2 vs d1 | 33 | 50 | -0.117 | 0.0018 |
| bias_rate_0.005 | bias | d1 vs fixed | 50 | 50 | -8.886 | < 0.0001 |
| bias_rate_0.005 | bias | d2 vs fixed | 50 | 50 | -7.041 | < 0.0001 |
| bias_rate_0.005 | bias | d2 vs d1 | 0 | 50 | 1.937 | < 0.0001 |
| onset_300 | bias | d1 vs fixed | 50 | 50 | -2.189 | < 0.0001 |
| onset_300 | bias | d2 vs fixed | 44 | 50 | -0.382 | < 0.0001 |
| onset_300 | bias | d2 vs d1 | 0 | 50 | 1.807 | < 0.0001 |
| onset_300 | stuck | d1 vs fixed | 48 | 50 | -1.143 | < 0.0001 |
| onset_300 | stuck | d2 vs fixed | 44 | 50 | -1.155 | < 0.0001 |
| onset_300 | stuck | d2 vs d1 | 23 | 50 | 0.002 | 0.6528 |
| onset_300 | missing | d1 vs fixed | 13 | 50 | 0.034 | < 0.0001 |
| onset_300 | missing | d2 vs fixed | 9 | 50 | 0.025 | < 0.0001 |
| onset_300 | missing | d2 vs d1 | 20 | 50 | 0.011 | 0.3230 |
| duration_60 | bias | d1 vs fixed | 21 | 50 | 0.016 | 0.2780 |
| duration_60 | bias | d2 vs fixed | 22 | 50 | 0.01 | 0.4920 |
| duration_60 | bias | d2 vs d1 | 31 | 50 | -0.031 | 0.2412 |
| duration_60 | stuck | d1 vs fixed | 33 | 50 | -0.121 | 0.0018 |
| duration_60 | stuck | d2 vs fixed | 26 | 50 | -0.033 | 0.0823 |
| duration_60 | stuck | d2 vs d1 | 20 | 50 | 0.042 | 0.0321 |
| duration_60 | missing | d1 vs fixed | 12 | 50 | 0.041 | < 0.0001 |
| duration_60 | missing | d2 vs fixed | 12 | 50 | 0.071 | < 0.0001 |
| duration_60 | missing | d2 vs d1 | 23 | 50 | 0.011 | 0.3000 |

## Table 4. When is the bias detected? (U-turn analysis)

| bias onset [s] | fault window has a U-turn | D1 detected | D1 first flag on a U-turn | D2 detected | D2 first flag on a U-turn | D2 max score, straight | D2 max score, U-turn | D2 threshold |
|---|---|---|---|---|---|---|---|---|
| 150 | True | 48/50 | 43/48 | 49/50 | 47/49 | 0.501 | 0.679 | 0.621 |
| 300 | False | 36/50 | 0/36 | 3/50 | 0/3 | 0.57 | nan | 0.621 |
