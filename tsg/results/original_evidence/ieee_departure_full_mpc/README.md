# IEEE TSG supporting evaluation

The new run compares the ten frozen IEEE-69/Caltech proposal policies, the tuned reference and full-horizon MPC on the archived random-split held-out episodes. Each connected session receives a fixed rounded zero-mean departure-time perturbation with a pre-rounding standard deviation of four 15-minute steps. True departures still determine service. The error is deterministic for a test episode, slot and arrival step and is shared across methods. The departure-error base seed is 777. Test simulator seeds are 2000 through 2019, paired with the ordered test dates in the raw result. Policy checkpoint seeds are 0 through 9. The residual world model is refit on the separate setup pool using seed 0, and calibration uses separate dates. This is one feeder-site configuration and one departure-error realization per episode.

COMMAND.txt records the command and environment. SHA256SUMS.txt identifies the run code and checkpoints. The checkpoint binaries and ACN-Data session CSV are external inputs. The archived comparison sources and runner are included under their repository-relative paths.

## Result keys

- Learned cost, service and AC violations come from pathwise.seed0 through seed9 under qp, using per_day, served and viol.
- Reference outcomes are under reference. Full-horizon outcomes are under mpc.full. Both use per_day, served and viol; MPC solver diagnostics use lp_solves and lp_failures.
- The runner's native comparison is mpc.full.proposed_vs_this. mpc_report.json separately uses paired episode resampling of the relative mean-cost difference, averaging learned costs over the fixed ten checkpoints before resampling.
- The archived-baseline sensitivity analysis uses pathwise.seed*.qp.per_day and baselines.lagrangian_penalty.*_seed*.then_qp.per_day within each archived matched run. lagrangian_audit.json gives the full-precision paired contrasts, using Bonferroni-adjusted percentile intervals across the four recorded variants and four worlds. These intervals treat the recorded policy seeds as fixed and describe uncertainty across the recorded test episodes.
- The exploratory change in the learned-minus-MPC cost gap pairs the noisy run with the archived nominal full-MPC run on identical dates. The report checks replay agreement against the separate archived noisy run for the reference and learned arms. The gap change combines archived and fresh runs and covers only the tested departure-error draw.

Analysis script commit 91437026a72eea46bfbd2fd74d6bcbcd77b9d845. The simulator is identified by file hashes in SHA256SUMS.txt.
