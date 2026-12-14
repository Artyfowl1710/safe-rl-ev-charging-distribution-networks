#!/usr/bin/env bash
# SMOKE TEST of the whole review pack (minutes, CPU).  Checks wiring only; the numbers it prints are NOT results.
#   bash scripts/smoke_review_pack.sh            -> everything below, ~10-25 min on one CPU core (first run builds nothing; it only trains 2 tiny policies)
#   DEVICE=cuda bash scripts/smoke_review_pack.sh
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=.
DEVICE=${DEVICE:-cpu}; OUT=${OUT:-docs/study_new/review_pack_smoke}; mkdir -p "$OUT/shift"
step() { echo; echo "=================== $* ==================="; }

step "1/8 unit tests (new MPC tests + twin + QP layer)"
python -m pytest -q tests/test_mpc.py tests/test_diffenv.py tests/test_qp_layer.py

step "2/8 MPC (myopic + 4-step) and heuristics behind the QP, IEEE-33/JPL, tiny budgets"
python scripts/e2e_pathwise.py --feeder ieee33 --site jpl --smoke --margin residual --nseeds 2 --mpc --mpc-horizons 1 4 --heuristics --device "$DEVICE" --out "$OUT/mpc_ieee33_jpl_random.json"

step "3/8 departure-time uncertainty (sigma = 2 steps = 30 min), same tiny setup"
python scripts/e2e_pathwise.py --feeder ieee33 --site jpl --smoke --margin residual --nseeds 2 --mpc --mpc-horizons 1 --dep-noise 2 --device "$DEVICE" --out "$OUT/depnoise_ieee33_jpl_s2.json"

step "4/8 training twin WITHOUT the final ray-scaling certificate (pgd_nocert), 1 tiny seed"
python scripts/e2e_pathwise.py --feeder ieee33 --site jpl --smoke --margin residual --nseeds 1 --restore pgd_nocert --device "$DEVICE" --out "$OUT/abl_nocert_ieee33_jpl.json"

step "5/8 Jacobian of the FULL restoration pipeline (2 days x 3 slots)"
python scripts/gor_full_pipeline.py --feeders ieee33 --site jpl --smoke --out "$OUT/gor_full.json"

step "6/8 sign of v_LDF - v_AC (1 day)"
python scripts/check_voltage_sign.py --feeders ieee33 --site jpl --smoke --out "$OUT/voltage_sign.json"

step "7/8 config / reproducibility details read from the code"
python scripts/dump_config_details.py --out "$OUT/config_details.md" > /dev/null && echo "wrote $OUT/config_details.md"

step "8/8 tables"
python scripts/make_review_tables.py --dir "$OUT" --out "$OUT/tables"
echo; echo "SMOKE OK -> $OUT/tables/tables.md"
