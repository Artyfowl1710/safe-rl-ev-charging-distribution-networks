#!/usr/bin/env bash
# THE THREE EXTRA EXPERIMENTS requested by the supervisor (run from the repository root; none retrains the proposed policies):
#   X1  matched 10-seed Lagrangian / TD3 baselines (IEEE paper)                      GPU recommended, ~ (10/3) x the baseline stage per world
#   X2  adaptive ES attacker trained against the two-sided residual detector (E19)   ~1 h GPU for the ES training + minutes of evaluation (ieee33_jpl)
#   X3  targeted detector checks E15-E18 on the two secondary worlds                 evaluation-only, ~15 min per world on 2 CPU cores after the ~5 min world build
# Usage:   DEVICE=cuda bash scripts/run_extra_experiments.sh [x1|x2|x3|all]     (default all; the three parts are independent and can run on different machines)
set -euo pipefail
export PYTHONPATH=.; DEVICE=${DEVICE:-cuda}; PART=${1:-all}; THREADS=${THREADS:-2}; mkdir -p logs
if [ "$PART" = x1 ] || [ "$PART" = all ]; then
  DEVICE=$DEVICE bash scripts/run_matched_baselines.sh
  python scripts/make_ieee_v3_tables.py --dir docs/study_new/full_cuda --matched docs/study_new/matched --out docs/paper_ieee/generated
fi
if [ "$PART" = x2 ] || [ "$PART" = all ]; then
  mkdir -p results/acm_targeted/ieee33_jpl && cp -n results/acm_full/ieee33_jpl/E4.json results/acm_targeted/ieee33_jpl/   # non-adaptive ES parameters for comparison
  python scripts/acm_suite.py --exp E19 --feeder ieee33 --site jpl --scale full --out results/acm_targeted --load-policies policies/ieee33_jpl --device $DEVICE --threads $THREADS 2>&1 | tee logs/acm_E19_ieee33_jpl.log
fi
if [ "$PART" = x3 ] || [ "$PART" = all ]; then
  for W in ieee69:jpl ieee33:caltech; do F=${W%%:*}; S=${W##*:}; T=${F}_${S}
    mkdir -p results/acm_targeted/$T && cp -n results/acm_full/ieee33_jpl/E4.json results/acm_targeted/$T/    # transferred ES attacker parameters (trained on ieee33_jpl)
    python scripts/acm_suite.py --exp E15,E16,E17,E18 --feeder $F --site $S --scale full --out results/acm_targeted --load-policies policies/$T --device $DEVICE --threads $THREADS 2>&1 | tee logs/acm_targeted_$T.log
  done
fi
[ -d results/acm_targeted/ieee33_jpl ] && python scripts/acm_targeted_tables.py --dir results/acm_targeted --stored results/acm_full --out docs/paper_acm/generated --world ieee33_jpl
for T in ieee69_jpl ieee33_caltech; do   # secondary worlds go to their own folder (the primary-world tables are what main.tex includes; add secondary ones to the appendix if wanted)
  [ -d results/acm_targeted/$T ] && python scripts/acm_targeted_tables.py --dir results/acm_targeted --stored results/acm_full --out docs/paper_acm/generated/secondary_$T --world $T || true; done
python scripts/detector_extra_metrics.py --dir results/acm_full --out docs/paper_acm/generated --prevalence 0.05 || true
echo "done. Then: report numbers honestly (see docs/FINAL_RUNBOOK.md section B3) and recompile docs/paper_acm and docs/paper_ieee."
