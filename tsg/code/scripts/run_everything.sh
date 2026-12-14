#!/usr/bin/env bash
# ONE command for everything (code fixes, v1 reproduction, TD3/Lagrangian baselines, certificate/statistics re-analysis, ASIA CCS security suite, manuscript tables).
#   MODE=full DEVICE=cuda bash scripts/run_everything.sh        # the real run
#   MODE=pilot bash scripts/run_everything.sh                   # reduced ACM suite (the main runner then uses MODE=full only if you set MAIN_MODE)
#   MODE=smoke bash scripts/run_everything.sh                   # minutes, wiring check only
set -euo pipefail
MODE=${MODE:-smoke}; DEVICE=${DEVICE:-cpu}; MAIN_MODE=${MAIN_MODE:-$MODE}
[ "$MAIN_MODE" = pilot ] && MAIN_MODE=smoke       # the main runner knows smoke|full only
export PYTHONPATH=.
echo "== 1/5 unit tests"; python -m pytest -q tests
echo "== 2/5 main study (v3 defaults, v1 reproduction, baselines incl. TD3 + dual Lagrangian, certificate with audit, shifts, transfer, FDI pilot, ablations) -> docs/study_new/${MAIN_MODE}_${DEVICE}, policies/"
MODE=$MAIN_MODE DEVICE=$DEVICE bash scripts/run_new_experiments.sh
echo "== 3/5 ASIA CCS security suite -> results/acm_${MODE}"
MODE=$MODE DEVICE=$DEVICE bash scripts/run_acm_suite.sh
echo "== 4/5 manuscript inputs -> docs/paper_acm/generated (done inside step 3)"
echo "== 5/5 compile"
( cd docs/paper_acm && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main ) || echo "LaTeX needs attention (see docs/paper_acm/main.log)"
echo "Outputs: docs/study_new/${MAIN_MODE}_${DEVICE}/{tables.md,corrected_reanalysis.md}, results/acm_${MODE}/, docs/paper_acm/{generated/,main.pdf}"
