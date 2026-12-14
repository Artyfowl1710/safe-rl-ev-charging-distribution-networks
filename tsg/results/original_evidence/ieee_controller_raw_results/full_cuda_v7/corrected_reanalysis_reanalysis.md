## A. Headline comparison (corrected statistics)

seed-level = one relative change per policy (n = seeds); day-level = seed-averaged policy vs reference, paired over test days (n = days); cluster = bootstrap over seeds and days. Seeds share the test days, so the day-level p-value is not an independent-replication p-value. Floating-point residue (<1e-3 cost units) is a tie.

| run | seeds (no-change) | ref | learned | seed-level mean [95% t-CI] | day-level paired CI95 (rel.) | days better/worse/tied | Wilcoxon p (ties removed) | cluster-bootstrap CI95 | learned-only mean |
|---|---|---|---|---|---|---|---|---|---|
| ieee33_caltech_chrono2019_residual | 10 (0) | 320.6 | 318.1 | -0.77% [-1.04, -0.51] | [-1.94, +0.35]% | 8/12/0 | 0.729 | [-1.88, +0.39]% | -0.77% |
| ieee33_caltech_random_residual | 10 (0) | 386.3 | 379.5 | -1.76% [-1.85, -1.66] | [-3.77, -0.25]% | 12/8/0 | 0.0759 | [-3.52, -0.27]% | -1.76% |
| ieee33_jpl_chrono2019_residual | 10 (0) | 970.7 | 896.5 | -7.64% [-7.80, -7.49] | [-10.65, -4.48]% | 17/3/0 | 0.000261 | [-9.28, -5.52]% | -7.64% |
| ieee33_jpl_fdi | 3 (0) | 755.8 | 695.8 | -7.94% [-8.48, -7.40] | [-10.56, -5.20]% | 18/2/0 | 6.29e-05 | [-10.02, -5.98]% | -7.94% |
| ieee33_jpl_random_fbase | 10 (0) | 762.1 | 702.6 | -7.81% [-7.92, -7.69] | [-10.31, -5.21]% | 18/2/0 | 4.77e-05 | [-9.74, -6.05]% | -7.81% |
| ieee33_jpl_random_none | 10 (0) | 754.5 | 695.8 | -7.77% [-8.13, -7.42] | [-10.49, -4.87]% | 16/4/0 | 0.00021 | [-10.03, -5.63]% | -7.77% |
| ieee33_jpl_random_residual | 10 (0) | 755.8 | 696.8 | -7.80% [-8.11, -7.49] | [-10.36, -5.13]% | 18/2/0 | 8.2e-05 | [-9.82, -5.95]% | -7.80% |
| ieee33_jpl_random_residual_beta0.5 | 10 (0) | 755.8 | 718.1 | -4.99% [-5.11, -4.86] | [-6.90, -3.03]% | 18/2/0 | 6.29e-05 | [-6.25, -3.64]% | -4.99% |
| ieee33_jpl_random_residual_ray | 10 (0) | 755.8 | 696.8 | -7.81% [-8.02, -7.59] | [-10.48, -4.98]% | 16/4/0 | 0.000168 | [-9.95, -5.79]% | -7.81% |
| ieee33_jpl_random_residual_v1repro | 10 (1) | 755.8 | 719.8 | -4.76% [-5.96, -3.56] | [-6.48, -2.99]% | 18/2/0 | 4.77e-05 | [-6.30, -3.25]% | -5.29% |
| ieee33_jpl_shift1.3_1.0 | 3 (0) | 755.8 | 695.8 | -7.94% [-8.48, -7.40] | [-10.56, -5.20]% | 18/2/0 | 6.29e-05 | [-10.02, -5.98]% | -7.94% |
| ieee33_jpl_shift1.45_1.0 | 3 (0) | 755.8 | 695.8 | -7.94% [-8.48, -7.40] | [-10.56, -5.20]% | 18/2/0 | 6.29e-05 | [-10.02, -5.98]% | -7.94% |
| ieee33_jpl_shift1.6_1.1 | 3 (0) | 777.7 | 717.7 | -7.72% [-8.24, -7.19] | [-10.17, -5.16]% | 18/2/0 | 1.91e-05 | [-9.58, -5.96]% | -7.72% |
| ieee69_caltech_chrono2019_residual | 10 (0) | 413.4 | 401.2 | -2.95% [-2.99, -2.92] | [-4.28, -1.67]% | 15/5/0 | 0.000261 | [-3.92, -1.94]% | -2.95% |
| ieee69_caltech_random_residual | 10 (0) | 472.7 | 445.4 | -5.78% [-5.90, -5.66] | [-8.32, -3.46]% | 16/4/0 | 8.2e-05 | [-8.57, -3.34]% | -5.78% |
| ieee69_jpl_chrono2019_residual | 10 (0) | 1680.4 | 1656.6 | -1.42% [-1.50, -1.33] | [-2.18, -0.52]% | 17/3/0 | 0.0192 | [-2.05, -0.58]% | -1.42% |
| ieee69_jpl_fdi | 3 (0) | 1194.1 | 1169.4 | -2.07% [-2.22, -1.91] | [-2.68, -1.46]% | 19/1/0 | 5.72e-06 | [-3.32, -1.32]% | -2.07% |
| ieee69_jpl_random_fbase | 10 (0) | 1207.8 | 1183.7 | -1.99% [-2.05, -1.93] | [-2.58, -1.41]% | 19/1/0 | 5.72e-06 | [-3.21, -1.22]% | -1.99% |
| ieee69_jpl_random_none | 10 (0) | 1190.6 | 1172.4 | -1.53% [-1.61, -1.44] | [-2.10, -0.97]% | 17/3/0 | 4.77e-05 | [-2.59, -0.85]% | -1.53% |
| ieee69_jpl_random_residual | 10 (0) | 1194.1 | 1169.6 | -2.05% [-2.11, -1.99] | [-2.66, -1.45]% | 19/1/0 | 5.72e-06 | [-3.28, -1.27]% | -2.05% |
| ieee69_jpl_random_residual_ray | 10 (0) | 1194.1 | 1183.4 | -0.90% [-1.07, -0.73] | [-1.17, -0.63]% | 19/1/0 | 1.34e-05 | [-1.48, -0.54]% | -0.90% |
| ieee69_jpl_random_residual_v1repro | 10 (1) | 1194.1 | 1175.8 | -1.54% [-1.92, -1.15] | [-2.06, -1.01]% | 18/2/0 | 1.91e-05 | [-2.52, -0.88]% | -1.71% |
| ieee69_jpl_shift1.3_1.0 | 3 (0) | 1194.1 | 1169.4 | -2.07% [-2.22, -1.91] | [-2.68, -1.46]% | 19/1/0 | 5.72e-06 | [-3.32, -1.32]% | -2.07% |
| ieee69_jpl_shift1.45_1.0 | 3 (0) | 1194.1 | 1169.4 | -2.07% [-2.22, -1.91] | [-2.68, -1.46]% | 19/1/0 | 5.72e-06 | [-3.32, -1.32]% | -2.07% |
| ieee69_jpl_shift1.6_1.1 | 3 (0) | 1208.5 | 1184.5 | -1.98% [-2.13, -1.83] | [-2.57, -1.40]% | 19/1/0 | 5.72e-06 | [-3.19, -1.25]% | -1.98% |
| transfer33to69_jpl | 10 (0) | 1194.1 | 1174.2 | -1.67% [-1.73, -1.60] | [-2.21, -1.11]% | 18/2/0 | 4.77e-05 | [-2.75, -1.00]% | -1.67% |
| transfer33to69_jpl_sourcemargins | 10 (0) | 1193.3 | 1173.4 | -1.67% [-1.74, -1.60] | [-2.22, -1.11]% | 18/2/0 | 4.77e-05 | [-2.77, -1.00]% | -1.67% |

## B. Baseline provenance audit (are 69-bus rows copies of 33-bus rows?)

| site | baseline | ieee33 cost | ieee69 cost | per-day arrays identical? | violating-step rate 33 / 69 | interpretation |
|---|---|---|---|---|---|---|
| caltech | pocs_k10_no_qp | 385.7 | 483.1 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | pocs_k10_then_qp | 385.7 | 483.1 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed0.3_seed0 | 383.7 | 387.8 | False | 0.0000 / 0.0911 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed3.0_seed0 | 383.7 | 478.6 | False | 0.0000 / 0.0552 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed30.0_seed0 | 383.7 | 666.2 | False | 0.0000 / 0.0005 | differs (grid-dependent) |
| caltech | lagrangian_raw_dual_seed0 | 383.7 | 406.4 | False | 0.0000 / 0.0807 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed0.3_seed1 | 381.2 | 388.9 | False | 0.0000 / 0.0901 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed3.0_seed1 | 381.2 | 485.2 | False | 0.0000 / 0.0523 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed30.0_seed1 | 381.2 | 657.0 | False | 0.0000 / 0.0008 | differs (grid-dependent) |
| caltech | lagrangian_raw_dual_seed1 | 381.2 | 408.1 | False | 0.0000 / 0.0789 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed0.3_seed2 | 381.4 | 387.7 | False | 0.0000 / 0.0896 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed3.0_seed2 | 381.4 | 492.5 | False | 0.0000 / 0.0490 | differs (grid-dependent) |
| caltech | lagrangian_raw_fixed30.0_seed2 | 381.4 | 621.4 | False | 0.0000 / 0.0023 | differs (grid-dependent) |
| caltech | lagrangian_raw_dual_seed2 | 381.4 | 405.6 | False | 0.0000 / 0.0807 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed0.3_seed0 | 383.7 | 452.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed3.0_seed0 | 383.7 | 495.1 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed30.0_seed0 | 383.7 | 665.5 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_dual_seed0 | 383.7 | 455.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed0.3_seed1 | 381.4 | 452.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed3.0_seed1 | 381.4 | 499.8 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed30.0_seed1 | 381.4 | 656.0 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_dual_seed1 | 381.4 | 455.5 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed0.3_seed2 | 381.4 | 451.3 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed3.0_seed2 | 381.4 | 504.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_fixed30.0_seed2 | 381.4 | 620.4 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | lagrangian_then_qp_dual_seed2 | 381.4 | 454.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | td3_raw_seed0 | 580.8 | 568.7 | False | 0.0005 / 0.0526 | differs (grid-dependent) |
| caltech | td3_raw_seed1 | 582.7 | 576.0 | False | 0.0036 / 0.0648 | differs (grid-dependent) |
| caltech | td3_then_qp_seed0 | 579.3 | 548.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | td3_then_qp_seed1 | 575.7 | 585.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| caltech | reference_raw_no_qp | 386.1 | 456.9 | False | 0.0000 / 0.0729 | differs (grid-dependent) |
| jpl | pocs_k10_no_qp | 777.8 | 1231.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | pocs_k10_then_qp | 777.8 | 1231.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed0.3_seed0 | 647.8 | 655.7 | False | 0.0435 / 0.1703 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed3.0_seed0 | 735.4 | 1157.8 | False | 0.0255 / 0.1185 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed30.0_seed0 | 968.7 | 1523.5 | False | 0.0031 / 0.0068 | differs (grid-dependent) |
| jpl | lagrangian_raw_dual_seed0 | 661.6 | 1044.3 | False | 0.0370 / 0.1292 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed0.3_seed1 | 647.4 | 651.7 | False | 0.0437 / 0.1695 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed3.0_seed1 | 720.1 | 1134.7 | False | 0.0271 / 0.1206 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed30.0_seed1 | 944.2 | 1477.5 | False | 0.0021 / 0.0221 | differs (grid-dependent) |
| jpl | lagrangian_raw_dual_seed1 | 670.9 | 1065.9 | False | 0.0344 / 0.1281 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed0.3_seed2 | 652.0 | 669.2 | False | 0.0419 / 0.1698 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed3.0_seed2 | 722.7 | 1154.9 | False | 0.0271 / 0.1185 | differs (grid-dependent) |
| jpl | lagrangian_raw_fixed30.0_seed2 | 1003.8 | 1511.4 | False | 0.0018 / 0.0089 | differs (grid-dependent) |
| jpl | lagrangian_raw_dual_seed2 | 666.7 | 1037.6 | False | 0.0362 / 0.1313 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed0.3_seed0 | 696.6 | 1175.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed3.0_seed0 | 756.3 | 1282.2 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed30.0_seed0 | 970.6 | 1525.0 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_dual_seed0 | 702.3 | 1238.2 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed0.3_seed1 | 696.9 | 1176.1 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed3.0_seed1 | 742.6 | 1272.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed30.0_seed1 | 946.6 | 1485.1 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_dual_seed1 | 708.6 | 1245.2 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed0.3_seed2 | 699.8 | 1179.8 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed3.0_seed2 | 745.0 | 1278.5 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_fixed30.0_seed2 | 1004.6 | 1513.6 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | lagrangian_then_qp_dual_seed2 | 708.0 | 1235.4 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | td3_raw_seed0 | 939.7 | 985.2 | False | 0.0549 / 0.1557 | differs (grid-dependent) |
| jpl | td3_raw_seed1 | 917.8 | 820.8 | False | 0.0404 / 0.1510 | differs (grid-dependent) |
| jpl | td3_then_qp_seed0 | 875.3 | 1257.7 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | td3_then_qp_seed1 | 913.7 | 1224.9 | False | 0.0000 / 0.0000 | differs (grid-dependent) |
| jpl | reference_raw_no_qp | 841.2 | 841.2 | True | 0.0549 / 0.1419 | same actions, grid-independent cost (no projection => the grid cannot change what is bought); only violations differ. NOT a copy-paste error. |

## C. Head-to-head table with feasibility masking

A row that violates constraints (exact AC) is NOT cost-comparable with a feasible method: its cost advantage is bought by violating. Its 'vs ref' is shown in brackets and marked INFEASIBLE.

| run | method | cost | vs ref | violating-step rate | served | comparable? |
|---|---|---|---|---|---|---|
| ieee33_caltech_random_residual | reference (+QP) | 386.3 | 0 | 0.0000 | 0.808 | yes |
| ieee33_caltech_random_residual | pocs_k10_no_qp | 385.7 | -0.16% | 0.0000 | 0.809 | yes |
| ieee33_caltech_random_residual | pocs_k10_then_qp | 385.7 | -0.16% | 0.0000 | 0.809 | yes |
| ieee33_caltech_random_residual | lagrangian_raw_fixed0.3_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_raw_fixed3.0_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_raw_fixed30.0_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_raw_dual_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_then_qp_fixed0.3_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_then_qp_fixed3.0_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_then_qp_fixed30.0_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | lagrangian_then_qp_dual_seed0 | 383.7 | -0.68% | 0.0000 | 0.810 | yes |
| ieee33_caltech_random_residual | td3_raw_seed0 | 580.8 | [+50.35%] | 0.0005 | 0.637 | NO - INFEASIBLE |
| ieee33_caltech_random_residual | td3_then_qp_seed0 | 579.3 | +49.97% | 0.0000 | 0.637 | yes |
| ieee33_caltech_random_residual | reference_raw_no_qp | 386.1 | -0.06% | 0.0000 | 0.809 | yes |
| ieee33_caltech_random_residual | OURS | 379.5 | -1.76% | 0.0000 | 0.812 | yes |
| ieee33_jpl_random_residual | reference (+QP) | 755.8 | 0 | 0.0000 | 0.920 | yes |
| ieee33_jpl_random_residual | pocs_k10_no_qp | 777.8 | +2.91% | 0.0000 | 0.911 | yes |
| ieee33_jpl_random_residual | pocs_k10_then_qp | 777.8 | +2.91% | 0.0000 | 0.911 | yes |
| ieee33_jpl_random_residual | lagrangian_raw_fixed0.3_seed0 | 647.8 | [-14.29%] | 0.0435 | 0.945 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | lagrangian_raw_fixed3.0_seed0 | 735.4 | [-2.70%] | 0.0255 | 0.885 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | lagrangian_raw_fixed30.0_seed0 | 968.7 | [+28.17%] | 0.0031 | 0.753 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | lagrangian_raw_dual_seed0 | 661.6 | [-12.47%] | 0.0370 | 0.935 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | lagrangian_then_qp_fixed0.3_seed0 | 696.6 | -7.83% | 0.0000 | 0.929 | yes |
| ieee33_jpl_random_residual | lagrangian_then_qp_fixed3.0_seed0 | 756.3 | +0.07% | 0.0000 | 0.878 | yes |
| ieee33_jpl_random_residual | lagrangian_then_qp_fixed30.0_seed0 | 970.6 | +28.41% | 0.0000 | 0.752 | yes |
| ieee33_jpl_random_residual | lagrangian_then_qp_dual_seed0 | 702.3 | -7.07% | 0.0000 | 0.921 | yes |
| ieee33_jpl_random_residual | td3_raw_seed0 | 939.7 | [+24.34%] | 0.0549 | 0.888 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | td3_then_qp_seed0 | 875.3 | +15.82% | 0.0000 | 0.864 | yes |
| ieee33_jpl_random_residual | reference_raw_no_qp | 841.2 | [+11.30%] | 0.0549 | 0.950 | NO - INFEASIBLE |
| ieee33_jpl_random_residual | OURS | 696.8 | -7.80% | 0.0000 | 0.926 | yes |
| ieee69_caltech_random_residual | reference (+QP) | 472.7 | 0 | 0.0000 | 0.720 | yes |
| ieee69_caltech_random_residual | pocs_k10_no_qp | 483.1 | +2.21% | 0.0000 | 0.709 | yes |
| ieee69_caltech_random_residual | pocs_k10_then_qp | 483.1 | +2.21% | 0.0000 | 0.709 | yes |
| ieee69_caltech_random_residual | lagrangian_raw_fixed0.3_seed0 | 387.8 | [-17.96%] | 0.0911 | 0.808 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | lagrangian_raw_fixed3.0_seed0 | 478.6 | [+1.26%] | 0.0552 | 0.671 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | lagrangian_raw_fixed30.0_seed0 | 666.2 | [+40.94%] | 0.0005 | 0.433 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | lagrangian_raw_dual_seed0 | 406.4 | [-14.01%] | 0.0807 | 0.781 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | lagrangian_then_qp_fixed0.3_seed0 | 452.6 | -4.25% | 0.0000 | 0.734 | yes |
| ieee69_caltech_random_residual | lagrangian_then_qp_fixed3.0_seed0 | 495.1 | +4.75% | 0.0000 | 0.647 | yes |
| ieee69_caltech_random_residual | lagrangian_then_qp_fixed30.0_seed0 | 665.5 | +40.79% | 0.0000 | 0.433 | yes |
| ieee69_caltech_random_residual | lagrangian_then_qp_dual_seed0 | 455.6 | -3.62% | 0.0000 | 0.723 | yes |
| ieee69_caltech_random_residual | td3_raw_seed0 | 568.7 | [+20.31%] | 0.0526 | 0.669 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | td3_then_qp_seed0 | 548.9 | +16.12% | 0.0000 | 0.639 | yes |
| ieee69_caltech_random_residual | reference_raw_no_qp | 456.9 | [-3.34%] | 0.0729 | 0.815 | NO - INFEASIBLE |
| ieee69_caltech_random_residual | OURS | 445.4 | -5.78% | 0.0000 | 0.739 | yes |
| ieee69_jpl_random_residual | reference (+QP) | 1194.1 | 0 | 0.0000 | 0.698 | yes |
| ieee69_jpl_random_residual | pocs_k10_no_qp | 1231.6 | +3.14% | 0.0000 | 0.678 | yes |
| ieee69_jpl_random_residual | pocs_k10_then_qp | 1231.6 | +3.14% | 0.0000 | 0.678 | yes |
| ieee69_jpl_random_residual | lagrangian_raw_fixed0.3_seed0 | 655.7 | [-45.09%] | 0.1703 | 0.939 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | lagrangian_raw_fixed3.0_seed0 | 1157.8 | [-3.04%] | 0.1185 | 0.640 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | lagrangian_raw_fixed30.0_seed0 | 1523.5 | [+27.58%] | 0.0068 | 0.432 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | lagrangian_raw_dual_seed0 | 1044.3 | [-12.55%] | 0.1292 | 0.704 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | lagrangian_then_qp_fixed0.3_seed0 | 1175.6 | -1.55% | 0.0000 | 0.712 | yes |
| ieee69_jpl_random_residual | lagrangian_then_qp_fixed3.0_seed0 | 1282.2 | +7.38% | 0.0000 | 0.591 | yes |
| ieee69_jpl_random_residual | lagrangian_then_qp_fixed30.0_seed0 | 1525.0 | +27.71% | 0.0000 | 0.430 | yes |
| ieee69_jpl_random_residual | lagrangian_then_qp_dual_seed0 | 1238.2 | +3.69% | 0.0000 | 0.627 | yes |
| ieee69_jpl_random_residual | td3_raw_seed0 | 985.2 | [-17.50%] | 0.1557 | 0.818 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | td3_then_qp_seed0 | 1257.7 | +5.32% | 0.0000 | 0.661 | yes |
| ieee69_jpl_random_residual | reference_raw_no_qp | 841.2 | [-29.55%] | 0.1419 | 0.950 | NO - INFEASIBLE |
| ieee69_jpl_random_residual | OURS | 1169.6 | -2.05% | 0.0000 | 0.715 | yes |

## D. Certificate metrics (definitions in docs/SAFETY_METRICS.md)

| run | alpha | policy | V: AC-violation step rate | F: tightened rows unsatisfied by the executed action (model view) | V and not F | bound | V<=bound? | (V and not F)<=bound? |
|---|---|---|---|---|---|---|---|---|
| ieee33_caltech_random_residual | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_caltech_random_residual | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_caltech_random_residual | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_caltech_random_residual | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_caltech_random_residual | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_caltech_random_residual | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_caltech_random_residual | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_caltech_random_residual | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_caltech_random_residual | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_caltech_random_residual | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_caltech_random_residual | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_caltech_random_residual | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_jpl_random_residual | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_jpl_random_residual | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_jpl_random_residual | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_jpl_random_residual | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee33_jpl_random_residual | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_random_residual | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_random_residual | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_random_residual | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_random_residual | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_jpl_random_residual | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_jpl_random_residual | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_jpl_random_residual | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee33_jpl_shift1.3_1.0 | 0.05 | reference | 0.0000 | 0.1169 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.3_1.0 | 0.05 | random | 0.0000 | 0.1086 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.3_1.0 | 0.05 | seed0 | 0.0000 | 0.1138 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.45_1.0 | 0.05 | reference | 0.0008 | 0.6070 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.45_1.0 | 0.05 | random | 0.0010 | 0.5943 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.45_1.0 | 0.05 | seed0 | 0.0008 | 0.6141 | 0.0000 | 0.0607 | True | True |
| ieee33_jpl_shift1.6_1.1 | 0.05 | reference | 0.0820 | 0.9987 | 0.0000 | 0.0607 | False | True |
| ieee33_jpl_shift1.6_1.1 | 0.05 | random | 0.0823 | 0.9995 | 0.0000 | 0.0607 | False | True |
| ieee33_jpl_shift1.6_1.1 | 0.05 | seed0 | 0.0831 | 0.9984 | 0.0000 | 0.0607 | False | True |
| ieee69_caltech_random_residual | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_caltech_random_residual | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_caltech_random_residual | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_caltech_random_residual | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_caltech_random_residual | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_caltech_random_residual | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_caltech_random_residual | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_caltech_random_residual | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_caltech_random_residual | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_caltech_random_residual | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_caltech_random_residual | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_caltech_random_residual | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_jpl_random_residual | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_jpl_random_residual | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_jpl_random_residual | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_jpl_random_residual | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| ieee69_jpl_random_residual | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_random_residual | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_random_residual | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_random_residual | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_random_residual | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_jpl_random_residual | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_jpl_random_residual | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_jpl_random_residual | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| ieee69_jpl_shift1.3_1.0 | 0.05 | reference | 0.0000 | 0.1328 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.3_1.0 | 0.05 | random | 0.0000 | 0.1344 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.3_1.0 | 0.05 | seed0 | 0.0000 | 0.1328 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.45_1.0 | 0.05 | reference | 0.0010 | 0.7323 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.45_1.0 | 0.05 | random | 0.0010 | 0.7284 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.45_1.0 | 0.05 | seed0 | 0.0010 | 0.7328 | 0.0000 | 0.0607 | True | True |
| ieee69_jpl_shift1.6_1.1 | 0.05 | reference | 0.0990 | 0.9995 | 0.0000 | 0.0607 | False | True |
| ieee69_jpl_shift1.6_1.1 | 0.05 | random | 0.0990 | 0.9995 | 0.0000 | 0.0607 | False | True |
| ieee69_jpl_shift1.6_1.1 | 0.05 | seed0 | 0.0990 | 0.9995 | 0.0000 | 0.0607 | False | True |
| transfer33to69_jpl | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl_sourcemargins | 0.1 | reference | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl_sourcemargins | 0.1 | random | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl_sourcemargins | 0.1 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl_sourcemargins | 0.1 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.1104 | True | True |
| transfer33to69_jpl_sourcemargins | 0.05 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl_sourcemargins | 0.05 | random | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl_sourcemargins | 0.05 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl_sourcemargins | 0.05 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0607 | True | True |
| transfer33to69_jpl_sourcemargins | 0.01 | reference | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl_sourcemargins | 0.01 | random | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl_sourcemargins | 0.01 | seed0 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |
| transfer33to69_jpl_sourcemargins | 0.01 | seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0209 | True | True |

## Notes
- ieee33_jpl_random_residual_v1repro: non-learning seeds ['seed3']; train cost [(825.96, 825.96)] (flat = gradient never moved the policy)
- ieee69_jpl_random_residual_v1repro: non-learning seeds ['seed3']; train cost [(1323.26, 1323.26)] (flat = gradient never moved the policy)
- ieee33_jpl_shift1.6_1.1 alpha=0.05 reference: raw violation rate 0.0820 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9987 (decomposition is nearly vacuous when F~1)
- ieee33_jpl_shift1.6_1.1 alpha=0.05 random: raw violation rate 0.0823 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9995 (decomposition is nearly vacuous when F~1)
- ieee33_jpl_shift1.6_1.1 alpha=0.05 seed0: raw violation rate 0.0831 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9984 (decomposition is nearly vacuous when F~1)
- ieee69_jpl_shift1.6_1.1 alpha=0.05 reference: raw violation rate 0.0990 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9995 (decomposition is nearly vacuous when F~1)
- ieee69_jpl_shift1.6_1.1 alpha=0.05 random: raw violation rate 0.0990 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9995 (decomposition is nearly vacuous when F~1)
- ieee69_jpl_shift1.6_1.1 alpha=0.05 seed0: raw violation rate 0.0990 EXCEEDS the bound 0.0607; the guarantee covers only (V and not F)=0.0000 with F=0.9995 (decomposition is nearly vacuous when F~1)
