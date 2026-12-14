# TSG paper — code package and experiments to run

Everything needed to reproduce the paper's numbers and to run the experiments that did not fit on a laptop/CPU.
Feeders: IEEE-33, IEEE-69. Sites: JPL, Caltech (ACN-Data; the session CSVs are not redistributed, see ../README.md "Data"). Saved proposed policies (10 seeds per world) are in `policies/`.

## 0. One-click run (Linux)
```
chmod +x run_all.sh
./run_all.sh                 # creates .venv, installs requirements, detects the GPU, runs all five experiments in priority order, writes the summary
```
* Quick plumbing check first (~15 min, results meaningless): `SMOKE=1 ./run_all.sh`
* Subset / no GPU: `EXPS="tariff" WORLDS="ieee33_jpl ieee33_caltech" NSEEDS=3 DEVICE=cpu ./run_all.sh`
* It is resumable (re-run the same command after any interruption). Use `tmux` or `nohup ./run_all.sh &` for long runs.
* When finished, send back **`results_to_send_back.zip`** (contains `SUMMARY.txt`, raw JSON and the log).
* Requirements: Python 3.9+, `python3-venv`, about 3 GB disk for CUDA PyTorch, an NVIDIA GPU with >= 6 GB (IEEE-69 jobs fall back to CPU on out-of-memory; 69/Caltech needs > 6 GB RAM).

Manual alternative: `python scripts/run_gpu_experiments.py --exp tariff --worlds ieee33_caltech` (see section 1).

## 1. Experiments, in priority order
| # | `--exp` | Question it answers | Why it matters for the paper |
|---|---------|--------------------|------------------------------|
| 0 | `fixrerun` | Re-runs, with corrected code, the IEEE-69 (and Caltech) results that were wrong or missing in the CPU sandbox: load error x1.25/1.5/1.75 with and without the margin, frozen policy on another tariff, billing terms (10 seeds), and a second batch of 40 days. | Needed so every cell of the paper's robustness map and billing table has a clean source. **Run this first.** |
| 1 | `tariff` | Does retraining on another retail tariff recover the saving that a frozen policy loses? | On IEEE-33/JPL (CPU, 10 training days, 2 seeds) retraining gave -9.4% (TOU-EV-4) and -10.1% (CAISO RTP). Needed for the other 3 worlds with full 30 training days and 10 seeds. |
| 2 | `lag` | Does the policy still tie the best fixed-penalty Lagrangian when lambda < 0.3 on the other worlds? | The paper only has this extension on IEEE-33/JPL (result: no improvement below 0.3). |
| 3 | `deptrain` | Does training under noisy departures improve robustness (sigma = 4 steps = 60 min; draws 777/1777/2777)? | Currently the policy is trained on true departures only. |
| 4 | `unmet` | Does the saving survive retraining at other unserved-energy prices (default 1 and 4; paper 2)? | CPU result on IEEE-33/JPL (10 days, 2 seeds): -1.9% at 0.5, -6.9% at 2, -7.7% at 4. |
| 5 | `refine` | Amortisation gap: per-day refinement through the differentiable twin. `self` = FORESIGHT bound (uses the realised day, not deployable); `recent` = causal (5 earlier days). | CPU on IEEE-33/JPL: self -7.9% -> -10.6%; recent: no change. |

Manual commands (run_all.sh does this for you):
```
python scripts/run_gpu_experiments.py --exp fixrerun
```
```
python scripts/run_gpu_experiments.py --exp tariff
python scripts/run_gpu_experiments.py --exp lag
python scripts/run_gpu_experiments.py --exp deptrain
python scripts/run_gpu_experiments.py --exp unmet
python scripts/run_gpu_experiments.py --exp refine
```
Single world: add `--worlds ieee33_caltech`. Fewer seeds: `--nseeds 5`.
Rough time (from earlier GPU runs): ~5-6 min per policy seed on IEEE-33 (30 training days); IEEE-69 is slower and 69/Caltech may need the CPU fallback and >6 GB RAM.
Output: `results/gpu_exp/SUMMARY.txt` (plain-text tables for all five experiments) plus raw JSON in `results/gpu_exp/<exp>/`. Send back `results/gpu_exp/` (zip).

## 2. How to read results honestly (rules we follow in the paper)
* Safety (zero AC violations) is delivered by the exact QP, not by the learned policy; every method behind the QP has zero violations.
* The cost saving is mostly unserved-energy recovery plus peak (demand-charge) shaving, not price arbitrage. Report `cost excluding unmet` and `served fraction` next to total cost.
* Compare against the best baseline, with paired day-level intervals and a multiplicity note. A tie is a tie.
* `refine --refine-mode self` uses the realised day: report it only as a bound.

## 3. Reference CPU results already obtained (for sanity checks; folder `../results/new_cpu_runs/`)
`de/` data efficiency (2/5/10 training days), `rf/` refinement, `terms/` billing terms, `lu/` unmet price, `tr/` tariff retraining.
Your GPU numbers should be close for the same settings but not identical (floating point, 30 vs 10 training days).

## 4. Layout
`pifsrl/` library (differentiable twin `diffenv.py`, policy, QP safety layer, conformal margins) · `scripts/e2e_pathwise.py` main experiment script ·
`scripts/run_gpu_experiments.py` driver · `scripts/summarise_gpu_experiments.py` tables · `policies/` saved policies · `data/` tariffs (ACN session CSVs not included) · `tests/`.
Some modules (`pifsrl/defense.py`, `pifsrl/fdi_ext.py`) belong to a separate earlier study and are not used by these experiments.

## 5. Code fixes in this version (important if you compare with older result files)
* The reference rule is now selected only among *feasible* rules, and `--ref-kind {auto,safe_uncontrolled,edf_cap_<c>}` forces it for eval-only runs. Older IEEE-69 runs that passed `--caps 1.0` evaluated the saved policies around the wrong base rule (`edf_cap_1.0`); do not use them.
* With `--margin none` the reference rule is now always deployed behind the QP (older `none` runs on Caltech/IEEE-69 evaluated it unprojected), so `none` vs `residual` isolates the conformal margin.
* The driver no longer passes `--caps`: retraining jobs re-tune the reference over the full cap grid; eval-only jobs pass `--ref-kind`.
* Windows PowerShell (`-File` mode): pass several worlds comma-separated, e.g. `-Worlds ieee69_jpl,ieee33_caltech`.
