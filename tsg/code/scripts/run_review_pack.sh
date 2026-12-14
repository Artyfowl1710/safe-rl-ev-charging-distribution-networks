#!/usr/bin/env bash
# REVIEW PACK: everything the critical review asked for, in one command.  Run scripts/smoke_review_pack.sh FIRST.
#
#   DEVICE=cuda bash scripts/run_review_pack.sh                    # all stages, resumable (a stage whose output JSON exists is skipped)
#   STAGES="mpc depnoise" DEVICE=cuda bash scripts/run_review_pack.sh
#   WORLDS="ieee33:jpl" ... for a subset;   FORCE=1 to recompute;   CHRONO=1 to add the chronological-split MPC rows
#
# STAGES (default: all):
#   mpc       MPC family (myopic / 4-step / 16-step / full-day) + ToU-greedy + Optimal-Available behind the SAME QP and exact AC, on the 10 SAVED policies' test days
#   matched   10-seed Lagrangian (fixed lambdas + dual) and 10-seed TD3 through the QP   (scripts/run_matched_baselines.sh; the unmatched 3/2-seed baselines were the main fairness gap)
#   depnoise  departure-time uncertainty, sigma in {0, 2, 4} steps = {0, 30, 60} min (policies trained with TRUE departures, deployed with perturbed beliefs)
#   shift     impedance/load shift audit with CERT_SEEDS audited policies (the paper audited seed 0 only)
#   ablation  Cimmino WITHOUT the final ray certificate (--restore pgd_nocert), 10 seeds, JPL, both feeders  (the only stage that TRAINS; ~2 h per feeder on one GPU)
#   diag      full-pipeline Jacobian, voltage-sign check, config/reproducibility dump
#   tables    docs/study_new/review_pack/tables/{tables.md,*.tex} and the regenerated paper tables with price source / pooled audit
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=.
DEVICE=${DEVICE:-cpu}; OUT=${OUT:-docs/study_new/review_pack}; THREADS=${THREADS:-2}
WORLDS=${WORLDS:-"ieee33:jpl ieee69:jpl ieee33:caltech ieee69:caltech"}
STAGES=${STAGES:-"mpc matched depnoise shift ablation diag tables"}
MPC_H=${MPC_H:-"1 4 16 0"}; DEP_H=${DEP_H:-"1 16"}; DEP_SIGMAS=${DEP_SIGMAS:-"0 2 4"}; CERT_SEEDS=${CERT_SEEDS:-3}; FORCE=${FORCE:-0}; CHRONO=${CHRONO:-0}
mkdir -p "$OUT/shift" "$OUT/logs"
has() { [[ " $STAGES " == *" $1 "* ]]; }
todo() { [[ "$FORCE" = 1 || ! -s "$1" ]]; }
note() { echo; echo "=================== $* ($(date +%H:%M:%S)) ==================="; }
E2E="python scripts/e2e_pathwise.py --margin residual --device $DEVICE --threads $THREADS"

if has mpc; then
  for W in $WORLDS; do F=${W%%:*}; S=${W##*:}; f="$OUT/mpc_${F}_${S}_random.json"
    if todo "$f"; then note "MPC family  $F/$S  (random split, saved policies)"
      $E2E --feeder $F --site $S --nseeds 10 --eval-only --load-policies policies/${F}_${S} --mpc --mpc-horizons $MPC_H --heuristics --out "$f" 2>&1 | tee "$OUT/logs/mpc_${F}_${S}.log"; fi
    if [[ "$CHRONO" = 1 ]]; then fc="$OUT/mpc_${F}_${S}_chrono.json"
      if todo "$fc"; then note "MPC family  $F/$S  (chronological 2019 split; no learner, reference + MPC only)"
        $E2E --feeder $F --site $S --chrono 2019 --nseeds 0 --mpc --mpc-horizons $MPC_H --heuristics --out "$fc" 2>&1 | tee "$OUT/logs/mpc_${F}_${S}_chrono.log"; fi; fi
  done; fi

if has matched; then note "matched 10-seed Lagrangian + TD3 baselines"
  OUT_M="docs/study_new/matched"; mkdir -p "$OUT_M"
  if [[ "$FORCE" = 1 || ! -s "$OUT_M/e2e_ieee33_jpl_random_matched.json" ]]; then DEVICE=$DEVICE OUT=$OUT_M WORLDS="$WORLDS" bash scripts/run_matched_baselines.sh; fi; fi

if has depnoise; then
  for W in $WORLDS; do F=${W%%:*}; S=${W##*:}
    for SG in $DEP_SIGMAS; do f="$OUT/depnoise_${F}_${S}_s${SG}.json"
      if todo "$f"; then note "departure-time uncertainty sigma=${SG} steps  $F/$S"
        $E2E --feeder $F --site $S --nseeds 10 --eval-only --load-policies policies/${F}_${S} --mpc --mpc-horizons $DEP_H --dep-noise $SG --out "$f" 2>&1 | tee "$OUT/logs/dep_${F}_${S}_${SG}.log"; fi
    done; done; fi

if has shift; then
  for F in ieee33 ieee69; do
    for SH in "1.3 1.0" "1.45 1.0" "1.6 1.1"; do set -- $SH; Z=$1; L=$2; f="$OUT/shift/e2e_${F}_jpl_shift${Z}_${L}.json"
      if todo "$f"; then note "shift audit $F/jpl  impedance x$Z load x$L  (CERT_SEEDS=$CERT_SEEDS audited policies)"
        $E2E --feeder $F --site jpl --nseeds $CERT_SEEDS --eval-only --load-policies policies/${F}_jpl --cert --cert-seeds $CERT_SEEDS --alphas 0.05 --mismatch $Z --load-shift $L --out "$f" 2>&1 | tee "$OUT/logs/shift_${F}_${Z}_${L}.log"; fi
    done
    f="$OUT/shift/e2e_${F}_jpl_nominal.json"
    if todo "$f"; then note "nominal audit $F/jpl (${CERT_SEEDS} policies, pooled with the shifted rows)"
      $E2E --feeder $F --site jpl --nseeds $CERT_SEEDS --eval-only --load-policies policies/${F}_jpl --cert --cert-seeds $CERT_SEEDS --alphas 0.05 --out "$f" 2>&1 | tee "$OUT/logs/nominal_${F}.log"; fi
  done; fi

if has ablation; then
  for F in ieee33 ieee69; do f="$OUT/abl_nocert_${F}_jpl.json"
    if todo "$f"; then note "ablation: Cimmino WITHOUT the final ray certificate  $F/jpl  (10 seeds, trains)"
      $E2E --feeder $F --site jpl --nseeds 10 --restore pgd_nocert --out "$f" 2>&1 | tee "$OUT/logs/abl_nocert_${F}.log"; fi
  done; fi

if has diag; then
  note "full-pipeline Jacobian";  todo "$OUT/gor_full.json"     && python scripts/gor_full_pipeline.py --feeders ieee33 ieee69 --site jpl --ndays 6 --out "$OUT/gor_full.json"
  note "voltage-sign check";      todo "$OUT/voltage_sign.json" && python scripts/check_voltage_sign.py --feeders ieee33 ieee69 --site jpl --ndays 4 --out "$OUT/voltage_sign.json"
  note "config details";          python scripts/dump_config_details.py --out "$OUT/config_details.md" > /dev/null; echo "wrote $OUT/config_details.md"; fi

if has tables; then note "tables"
  python scripts/make_review_tables.py --dir "$OUT" --out "$OUT/tables"
  if [[ -s docs/study_new/matched/e2e_ieee33_jpl_random_matched.json ]]; then
    python scripts/make_ieee_v3_tables.py --dir docs/study_new/full_cuda --matched docs/study_new/matched --out docs/paper_ieee/generated_review
  else python scripts/make_ieee_v3_tables.py --dir docs/study_new/full_cuda --out docs/paper_ieee/generated_review; fi
fi
echo; echo "DONE. Read $OUT/tables/tables.md ; regenerated paper tables: docs/paper_ieee/generated_review/"
