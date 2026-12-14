# Suggested journal edits

## Departure-time uncertainty

On the IEEE-69/Caltech random split, we evaluated full-horizon MPC and ten frozen learned policies on the same 20 episodes under per-session departure errors with a 60-min standard deviation before rounding. The learned policy averaged $456.55 per 48-hour episode, compared with $488.57 for full-horizon MPC and $475.92 for the tuned rule. The paired cost difference against full-horizon MPC was -6.56% (95% episode-bootstrap interval [-9.35%, -4.11%]). The learned policy served 72.45% of requested energy, versus 69.29% for full-horizon MPC and 71.63% for the tuned rule. No arm recorded a simulated AC violation. The archived nominal comparison remains inconclusive. The noisy comparison covers one feeder/site and one error realization per episode, with no retraining for departure uncertainty.

Source is mpc_report.json, generated from ieee69_caltech_s4_full.json by scripts/tsg_supporting_eval_report.py.

## Matched learned baselines

In a sensitivity analysis across the 16 world-by-variant comparisons, the Bonferroni-adjusted episode-bootstrap interval for the best fixed-penalty comparator on IEEE-69/Caltech spans zero (learned minus baseline -1.62%, interval [-3.44%, 0.28%]). The corresponding interval on IEEE-69/JPL excludes zero (-0.57%, interval [-1.17%, -0.27%]). The adjusted intervals condition on the saved policy seeds. Qualify the claim of superiority to every Lagrangian variant on both IEEE-69 cases in Results and Discussion.

Source is lagrangian_audit.json, generated from the archived matched JSONs by scripts/tsg_supporting_eval_report.py.
