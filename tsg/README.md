# Residual EV-charging policy behind an exact QP safety layer (IEEE Trans. Smart Grid manuscript)

Code, saved policies, raw results and paper source for

> **Residual Learning for EV Charging Dispatch with a Differentiable Twin and Quadratic-Program Projection**
> M. Khatri, R. Kolluri. Manuscript under review (IEEE Transactions on Smart Grid). Compiled PDF: [`paper/TSG_paper_v26.pdf`](paper/TSG_paper_v26.pdf), LaTeX: [`paper/main.tex`](paper/main.tex).

This folder (`tsg/`) is self-contained and independent of the rest of the repository (the older federated V2G project at the repository root).
It reuses the library name `pifsrl`, but the copy in `tsg/code/pifsrl/` is the one the paper uses.

## What the paper does, in five lines
1. A **residual charging policy** (base rule + learned correction) is trained **end-to-end through a differentiable feeder twin** (LinDistFlow, pathwise Adam).
2. At deployment every proposal is projected by an **exact QP (OSQP/Clarabel)** on LinDistFlow rows tightened by **static, conformally calibrated margins**.
3. Every executed dispatch is audited by an **exact AC branch-flow solver**.
4. Worlds: **IEEE-33 / IEEE-69 feeders x JPL / Caltech** (ACN-Data) in a stress regime (2x EV load, 2/3 hub capacity, unmet-energy price 2 $/kWh).
5. Saving is measured against a **violation-free reference rule** that is tuned on training days (only feasible rules compete).

## Headline results (all traceable to JSON in `results/`)
| World | Cost change vs. reference (10 seeds, 20 test days) |
|---|---|
| IEEE-33/JPL | -7.8% |
| IEEE-69/JPL | -2.1% |
| IEEE-33/Caltech | -1.8% |
| IEEE-69/Caltech | -5.8% |

* **Safety comes from the QP, not the policy:** every method behind the QP records zero exact-AC violations at nominal load; the raw reference rule alone violates limits on up to 14% of steps.
* **The gain is mostly unmet-energy recovery** (plus peak shaving on IEEE-33/JPL), not cheaper energy. On IEEE-69/JPL and IEEE-33/Caltech the non-unmet cost actually rises.
* The policy beats model-free TD3 (9-33%) and POCS (2-10%) but is **statistically tied with the best fixed-penalty Lagrangian on three of four worlds** (Bonferroni/Holm over 16 comparisons).
* Under 60-minute departure errors the saving shrinks but persists, and the policy is 1.8-8.7% cheaper than full-horizon MPC (replanning every step) in all 12 world-draw runs.
* **Honest limitations** (also in the paper): the saving can reverse under a new tariff without retraining (IEEE-33/Caltech); the conformal margin gives limited protection against background-load or impedance error; the IEEE-33/Caltech 40-day interval includes zero; feeders are balanced single-phase; no PI-TD3 comparison; some retraining studies are short (IEEE-33, <=10 training days, 2 seeds).
* **Margins are static in all reported dispatch runs.** Adaptive conformal inference (ACI) is exercised only in the separate online-certificate and attack runs (`--cert`, `--fdi`).

## Layout
```
tsg/
  code/        library, scripts, saved policies, tests (run everything from here)
    pifsrl/        diffenv.py (differentiable twin), refrule.py (reference rule), calib.py (conformal margins),
                   mpc.py, td3_baseline.py, stats.py / evalstats.py, physics/, safety/, env/ ...
    scripts/       e2e_pathwise.py  <- main experiment script (training, QP deployment, AC audit, baselines, ablations)
                   run_gpu_experiments.py / summarise_gpu_experiments.py  <- experiment driver and summary tables
    policies/      saved residual policies, 10 seeds x 4 worlds
    data/          tariffs, CAISO prices, templates (NOT the ACN session CSVs, see "Data")
    tests/         unit tests (89 pass, 14 skip without session data)
    run_all.sh     one-click Linux runner for the compute-heavy experiments
    RUN_EXPERIMENTS.md   experiment list, commands, timing, code-fix history
  results/     raw JSON of every reported experiment (see "Where each claim comes from")
  analysis/    build_tables.py -> all_runs.csv, per_day_costs.csv, baselines_long.csv
  paper/       main.tex, figures, generated tables, figure scripts, change log
  BUGFIX_NOTES.md
```

## Setup
```bash
cd tsg/code
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # torch, numpy, scipy, cvxpy, osqp, matplotlib, pandas, pytest
python -m pytest tests -q              # 89 passed, 14 skipped (the skips need the ACN session CSVs)
```
Tested with Python 3.13 on CPU. CUDA is optional; the heavy experiments are much faster on a GPU (about 5-6 min per policy seed on IEEE-33, slower on IEEE-69; 69/Caltech needs more than 6 GB RAM).

## Data
* **ACN-Data sessions are not included**: the ACN-Data licence does not allow redistribution. Obtain the Caltech and JPL exports from the ACN-Data portal under your own account and place them as
  `code/data/caltech_local_sessions.csv` and `code/data/jpl_local_sessions.csv` (columns: `connectionTime, disconnectTime, doneChargingTime, kWhDelivered, stationID, userInputs, timezone`; period 2018-2021, weekdays). `python scripts/check_data.py` reports what the code sees.
* Tariffs (`tariff_*.csv`), the CAISO SP15 price file and templates are included; see `code/data/README.md` and `PRICE_PROVENANCE.txt`.
* **Without the session CSVs** you can still: read every saved result, rebuild all tables and figures from JSON, and run the unit tests that do not need sessions. Retraining and re-evaluation need the CSVs.

## Reproduce
**Tables and figures from the saved JSON (no sessions, no GPU):**
```bash
cd tsg/analysis && python build_tables.py            # all_runs.csv, per_day_costs.csv, baselines_long.csv
cd ../paper && python make_figs_v21.py               # Figs. 1, 2, 4, 5, 6
python make_billing_and_fig.py                       # Fig. 3 + billing numbers
python make_depfull_replan1.py                       # departure-error vs full-horizon MPC (replan every step)
pdflatex main.tex && pdflatex main.tex               # 10 pages
```
**Re-running experiments (needs the session CSVs):**
```bash
cd tsg/code
python scripts/e2e_pathwise.py --help                # all options (feeder, site, seeds, margin, reference rule, baselines, MPC, departure noise ...)
./run_all.sh                                         # six compute-heavy experiments, resumable; SMOKE=1 for a 15-minute plumbing check
```
See [`code/RUN_EXPERIMENTS.md`](code/RUN_EXPERIMENTS.md) for per-experiment commands (`fixrerun, tariff, lag, deptrain, unmet, refine`) and expected timings.

## Where each claim comes from
| Paper element | Evidence |
|---|---|
| Main table, 4 worlds, 10 seeds | `results/original_evidence/ieee_controller_raw_results/full_cuda_v7/e2e_<feeder>_<site>_random_residual.json` |
| POCS / TD3 / Lagrangian / MPC / heuristics | `.../matched/e2e_*_random_matched.json`, `.../review_pack/mpc_*_random.json` (Table III uses these; MPC-full here replans every four steps) |
| Billing-term decomposition (Fig. 3) | `results/new_cpu_runs/fix/terms10_<world>.json` |
| Second batch of 40 days | `results/professor_gpu_run/fixrerun/extra2_<world>.json` |
| Background-load error x1.25/1.5/1.75, margin on/off | `results/professor_gpu_run/fixrerun/ls_<world>_{residual,none}_<x>.json` |
| Impedance mismatch | `results/original_evidence/ieee_controller_raw_results/full_cuda/e2e_*shift*.json` |
| Frozen policy on another tariff; tariff retraining | `results/professor_gpu_run/fixrerun/tariff_frozen_*.json`, `results/professor_gpu_run/tariff/` |
| Unmet-energy price sweep | `results/professor_gpu_run/unmet/`, short-training runs in `results/new_cpu_runs/{lu,de}/` |
| Noisy-departure training | `results/professor_gpu_run/deptrain/` |
| 60-min departure error vs full-horizon MPC (replan every step) | `results/replan1_depnoise/` (12 runs + `summary.json`) |
| Lagrangian grid extension | `results/professor_gpu_run/lag/`, `results/new_cpu_runs/tsg_lag_ext/` |
| Foresight (amortisation) experiment | `results/professor_gpu_run/refine/` |
| Data efficiency | `results/new_cpu_runs/de/` |
| Ablations | `results/original_evidence/.../full_cuda_v7/*_{none,fbase,ray,v1repro,residual_beta0.5}.json` |

`results/new_cpu_runs/` holds the early CPU runs (some with 10 training days, 2 seeds); `results/professor_gpu_run/` holds the GPU re-runs with the corrected code. Superseded files from before the reference-rule fix are not included (see `BUGFIX_NOTES.md`).

## Important code notes
* The reference rule is selected only among **feasible** rules; `--ref-kind {auto,safe_uncontrolled,edf_cap_<c>}` forces it for eval-only runs.
* With `--margin none` the reference is always deployed behind the QP, so `none` vs `residual` isolates the conformal margin.
* `pifsrl/defense.py` and `pifsrl/fdi_ext.py` belong to an earlier attack/defence study and are not used for the paper's headline results.

## Citation, licence
Licence: see the repository root (`LICENSE`). If you use this work, please cite the manuscript above (a BibTeX entry will be added once the paper is published).
