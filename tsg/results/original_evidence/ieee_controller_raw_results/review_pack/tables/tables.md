# Review-pack tables (generated)

## A. MPC / heuristic baselines vs the proposed policy


### IEEE-33 / Caltech  (reference: edf_cap_0.6, $386.3/day)

| Method (all through the same exact QP) | $/day | vs reference | proposed vs this [95% day-bootstrap] | AC-viol. steps (with QP) | raw MPC viol. steps (no QP) |
|---|---|---|---|---|---|
| Reference | 386.3 | +0.00% | -- | 0.00% | -- |
| tou_greedy + QP | 414.2 | +7.21% | -8.36% [-11.7, -5.5] | 0.00% | -- |
| oa_peak + QP | 425.9 | +10.24% | -10.88% [-15.3, -7.0] | 0.00% | -- |
| MPC myopic (1 step) + QP | 429.4 | +11.15% | -11.61% [-15.1, -8.3] | 0.00% | 0.00% |
| MPC 4-step window + QP | 406.2 | +5.16% | -6.58% [-9.8, -3.7] | 0.00% | 0.00% |
| MPC 16-step window + QP | 401.9 | +4.02% | -5.56% [-8.2, -3.1] | 0.00% | 0.00% |
| MPC receding, full day + QP | 407.1 | +5.39% | -6.78% [-10.2, -3.8] | 0.00% | 0.00% |
| **Proposed (pathwise), 10-seed mean** | 379.5 | -1.76% | -- | 0.00% | -- |

MPC solver: myopic: 3840 LPs, 0 failures, 2.7 s; H4: 3840 LPs, 0 failures, 3.8 s; H16: 3840 LPs, 0 failures, 6.1 s; full: 1212 LPs, 0 failures, 3.9 s

### IEEE-33 / JPL  (reference: safe_uncontrolled, $755.8/day)

| Method (all through the same exact QP) | $/day | vs reference | proposed vs this [95% day-bootstrap] | AC-viol. steps (with QP) | raw MPC viol. steps (no QP) |
|---|---|---|---|---|---|
| Reference | 755.8 | +0.00% | -- | 0.00% | -- |
| tou_greedy + QP | 750.8 | -0.66% | -7.19% [-9.6, -4.7] | 0.00% | -- |
| oa_peak + QP | 788.7 | +4.35% | -11.64% [-16.4, -7.2] | 0.00% | -- |
| MPC myopic (1 step) + QP | 780.8 | +3.30% | -10.75% [-16.0, -6.3] | 0.00% | 0.00% |
| MPC 4-step window + QP | 741.6 | -1.88% | -6.03% [-9.7, -2.9] | 0.00% | 0.00% |
| MPC 16-step window + QP | 730.1 | -3.41% | -4.55% [-7.7, -2.0] | 0.00% | 0.00% |
| MPC receding, full day + QP | 734.3 | -2.84% | -5.10% [-8.4, -2.3] | 0.00% | 0.00% |
| **Proposed (pathwise), 10-seed mean** | 696.8 | -7.80% | -- | 0.00% | -- |

MPC solver: myopic: 3840 LPs, 0 failures, 2.9 s; H4: 3840 LPs, 0 failures, 5.4 s; H16: 3840 LPs, 0 failures, 12.0 s; full: 1236 LPs, 0 failures, 8.1 s

### IEEE-69 / Caltech  (reference: safe_uncontrolled, $472.7/day)

| Method (all through the same exact QP) | $/day | vs reference | proposed vs this [95% day-bootstrap] | AC-viol. steps (with QP) | raw MPC viol. steps (no QP) |
|---|---|---|---|---|---|
| Reference | 472.7 | +0.00% | -- | 0.00% | -- |
| tou_greedy + QP | 466.1 | -1.38% | -4.46% [-6.7, -2.5] | 0.00% | -- |
| oa_peak + QP | 484.4 | +2.49% | -8.07% [-11.7, -4.7] | 0.00% | -- |
| MPC myopic (1 step) + QP | 493.8 | +4.47% | -9.80% [-13.1, -6.6] | 0.00% | 0.00% |
| MPC 4-step window + QP | 473.2 | +0.11% | -5.88% [-8.7, -3.2] | 0.00% | 0.00% |
| MPC 16-step window + QP | 457.2 | -3.27% | -2.59% [-4.9, -0.5] | 0.00% | 0.00% |
| MPC receding, full day + QP | 451.5 | -4.48% | -1.36% [-3.7, +0.8] | 0.00% | 0.00% |
| **Proposed (pathwise), 10-seed mean** | 445.4 | -5.78% | -- | 0.00% | -- |

MPC solver: myopic: 3840 LPs, 0 failures, 3.5 s; H4: 3840 LPs, 0 failures, 6.5 s; H16: 3840 LPs, 0 failures, 12.7 s; full: 1212 LPs, 0 failures, 9.6 s

### IEEE-69 / JPL  (reference: safe_uncontrolled, $1194.1/day)

| Method (all through the same exact QP) | $/day | vs reference | proposed vs this [95% day-bootstrap] | AC-viol. steps (with QP) | raw MPC viol. steps (no QP) |
|---|---|---|---|---|---|
| Reference | 1194.1 | +0.00% | -- | 0.00% | -- |
| tou_greedy + QP | 1185.9 | -0.69% | -1.37% [-1.9, -0.8] | 0.00% | -- |
| oa_peak + QP | 1240.0 | +3.84% | -5.68% [-6.7, -4.6] | 0.00% | -- |
| MPC myopic (1 step) + QP | 1252.9 | +4.92% | -6.65% [-7.9, -5.3] | 0.00% | 0.00% |
| MPC 4-step window + QP | 1221.9 | +2.32% | -4.28% [-5.3, -3.2] | 0.00% | 0.00% |
| MPC 16-step window + QP | 1199.5 | +0.45% | -2.49% [-3.7, -1.3] | 0.00% | 0.00% |
| MPC receding, full day + QP | 1196.7 | +0.22% | -2.27% [-3.6, -1.0] | 0.00% | 0.00% |
| **Proposed (pathwise), 10-seed mean** | 1169.6 | -2.05% | -- | 0.00% | -- |

MPC solver: myopic: 3840 LPs, 0 failures, 4.0 s; H4: 3840 LPs, 0 failures, 9.2 s; H16: 3840 LPs, 0 failures, 24.3 s; full: 1236 LPs, 0 failures, 18.0 s

## B. Departure-time uncertainty (controllers believe a dwell time perturbed by N(0, sigma); vehicles still leave on time)

| Case | dep. error std | reference $/day | proposed $/day (vs ref) | proposed unmet-energy-driven change | best MPC $/day (vs ref) | AC-viol. steps proposed / ref / MPC |
|---|---|---|---|---|---|---|
| IEEE-33 / Caltech | 0 min | 386.3 (served 0.808) | 379.5 (-1.76%; served 0.812) | -- | H16 401.9 (+4.02%) | 0.00% / 0.00% / 0.00% |
| IEEE-33 / Caltech | 30 min | 387.8 (served 0.807) | 381.7 (-1.56%; served 0.809) | -- | H16 404.3 (+4.26%) | 0.00% / 0.00% / 0.00% |
| IEEE-33 / Caltech | 60 min | 388.3 (served 0.807) | 385.4 (-0.75%; served 0.806) | -- | H16 415.3 (+6.94%) | 0.00% / 0.00% / 0.00% |
| IEEE-33 / JPL | 0 min | 755.8 (served 0.920) | 696.8 (-7.80%; served 0.926) | -- | H16 730.1 (-3.41%) | 0.00% / 0.00% / 0.00% |
| IEEE-33 / JPL | 30 min | 756.4 (served 0.920) | 708.9 (-6.28%; served 0.918) | -- | H16 745.1 (-1.50%) | 0.00% / 0.00% / 0.00% |
| IEEE-33 / JPL | 60 min | 757.1 (served 0.920) | 726.4 (-4.05%; served 0.905) | -- | H16 757.5 (+0.06%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / Caltech | 0 min | 472.7 (served 0.720) | 445.4 (-5.78%; served 0.739) | -- | H16 457.2 (-3.27%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / Caltech | 30 min | 474.6 (served 0.718) | 450.6 (-5.05%; served 0.733) | -- | H16 470.1 (-0.94%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / Caltech | 60 min | 475.9 (served 0.716) | 456.5 (-4.07%; served 0.725) | -- | H16 479.2 (+0.68%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / JPL | 0 min | 1194.1 (served 0.698) | 1169.6 (-2.05%; served 0.715) | -- | H16 1199.5 (+0.45%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / JPL | 30 min | 1195.7 (served 0.697) | 1175.0 (-1.73%; served 0.710) | -- | H16 1212.4 (+1.40%) | 0.00% / 0.00% / 0.00% |
| IEEE-69 / JPL | 60 min | 1197.7 (served 0.696) | 1186.0 (-0.98%; served 0.701) | -- | H16 1224.5 (+2.23%) | 0.00% / 0.00% / 0.00% |

## C. Jacobian of the FULL deployed restoration pipeline

| Feeder | proposal | pipeline | GOR_radial mean | GOR_radial median | sigma_min mean | final ray scaling active |
|---|---|---|---|---|---|---|
| ieee33 | boxed_gamma1.0 (n=45) | ray | 4.71e-17 | 3.10e-17 | 7.0e-17 | 100% |
| ieee33 | boxed_gamma1.0 (n=45) | cimmino1_step | 5.11e-01 | 5.72e-01 | 5.0e-01 | -- |
| ieee33 | boxed_gamma1.0 (n=45) | cimmino10_nocert | 7.13e-02 | 7.25e-02 | 2.0e-02 | -- |
| ieee33 | boxed_gamma1.0 (n=45) | cimmino10_full | 5.27e-02 | 1.31e-16 | 1.4e-16 | 95.6% |
| ieee33 | over_gamma1.5 (n=54) | ray | 1.98e-17 | 1.64e-17 | 3.0e-17 | 100% |
| ieee33 | over_gamma1.5 (n=54) | cimmino1_step | 5.18e-01 | 5.90e-01 | 5.1e-01 | -- |
| ieee33 | over_gamma1.5 (n=54) | cimmino10_nocert | 6.47e-02 | 5.26e-02 | 2.8e-02 | -- |
| ieee33 | over_gamma1.5 (n=54) | cimmino10_full | 3.57e-02 | 1.85e-16 | 1.5e-16 | 92.6% |
| ieee69 | boxed_gamma1.0 (n=69) | ray | 2.67e-17 | 1.04e-17 | 3.0e-17 | 100% |
| ieee69 | boxed_gamma1.0 (n=69) | cimmino1_step | 6.79e-01 | 7.95e-01 | 6.8e-01 | -- |
| ieee69 | boxed_gamma1.0 (n=69) | cimmino10_nocert | 1.59e-01 | 8.74e-02 | 1.3e-01 | -- |
| ieee69 | boxed_gamma1.0 (n=69) | cimmino10_full | 2.46e-02 | 8.58e-17 | 1.0e-16 | 98.6% |
| ieee69 | over_gamma1.5 (n=71) | ray | 1.45e-17 | 7.67e-18 | 2.2e-17 | 100% |
| ieee69 | over_gamma1.5 (n=71) | cimmino1_step | 6.43e-01 | 6.87e-01 | 6.4e-01 | -- |
| ieee69 | over_gamma1.5 (n=71) | cimmino10_nocert | 1.59e-01 | 5.01e-02 | 1.4e-01 | -- |
| ieee69 | over_gamma1.5 (n=71) | cimmino10_full | 1.38e-02 | 7.20e-17 | 8.1e-17 | 95.8% |

## D. Sign of the LinDistFlow voltage error

| Feeder | proposals | steps | min(v_LDF - v_AC) | max(v_LDF - v_AC) | steps with LDF below AC | max v_AC | one-sided = two-sided |
|---|---|---|---|---|---|---|---|
| ieee33 | full_rate | 768 | -2.68e-04 | +1.67e-03 | 768 | 1.0294 | False |
| ieee33 | random | 768 | -2.68e-04 | +8.58e-04 | 768 | 1.0294 | False |
| ieee33 | idle | 768 | -2.67e-04 | +5.72e-04 | 768 | 1.0294 | False |
| ieee69 | full_rate | 768 | -2.39e-04 | +8.49e-04 | 768 | 1.0300 | False |
| ieee69 | random | 768 | -2.39e-04 | +8.68e-04 | 768 | 1.0300 | False |
| ieee69 | idle | 768 | -2.39e-04 | +8.37e-04 | 768 | 1.0300 | False |

## E. Safety audit pooled over all audited policies (alpha = 0.05)

| run | policies | steps | V (exact-AC viol.) | F (model-side flag) | V and not F | counterexamples |
|---|---|---|---|---|---|---|
| ieee33_jpl_nominal | 3 | 11520 | 0.00% | 0.00% | 0.00% | 0 |
| ieee33_jpl_shift1.3_1.0 | 3 | 11520 | 0.00% | 11.32% | 0.00% | 0 |
| ieee33_jpl_shift1.45_1.0 | 3 | 11520 | 0.06% | 63.24% | 0.00% | 0 |
| ieee33_jpl_shift1.6_1.1 | 3 | 11520 | 8.29% | 99.84% | 0.00% | 0 |
| ieee69_jpl_nominal | 3 | 11520 | 0.00% | 0.00% | 0.00% | 0 |
| ieee69_jpl_shift1.3_1.0 | 3 | 11520 | 0.00% | 13.28% | 0.00% | 0 |
| ieee69_jpl_shift1.45_1.0 | 3 | 11520 | 0.10% | 73.26% | 0.00% | 0 |
| ieee69_jpl_shift1.6_1.1 | 3 | 11520 | 9.90% | 99.95% | 0.00% | 0 |

## F. Restoration ablation incl. 'no final ray certificate' (10 seeds, random split, JPL)

| Feeder | default (Cimmino + cert) | ray scaling | Cimmino WITHOUT final ray cert | dead seeds (no cert) |
|---|---|---|---|---|
| ieee33_jpl | -7.80% | -7.81% | -7.96% | 0/10 |
| ieee69_jpl | -2.05% | -0.90% | -1.65% | 0/10 |
