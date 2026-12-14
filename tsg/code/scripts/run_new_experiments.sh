#!/usr/bin/env bash
# Items 8-10 + certificate + GOR.   MODE=smoke|full   DEVICE=cpu|cuda   (run from the repo root)
#   MODE=smoke DEVICE=cpu bash scripts/run_new_experiments.sh        # a few minutes
#   MODE=full  DEVICE=cpu bash scripts/run_new_experiments.sh        # see docs/NEW_EXPERIMENTS.md for wall-clock estimates
#   MODE=full  DEVICE=cuda bash scripts/run_new_experiments.sh
set -euo pipefail
MODE=${MODE:-smoke}; DEVICE=${DEVICE:-cpu}; OUT=docs/study_new/${MODE}_${DEVICE}; mkdir -p "$OUT" policies
export PYTHONPATH=.
SM=""; NS=10; [ "$MODE" = smoke ] && { SM="--smoke"; NS=2; }
run() { local t0=$(date +%s); "$@"; echo "[wall] $(( $(date +%s)-t0 ))s :: $*"; }
for F in ieee33 ieee69; do for SITE in jpl caltech; do
  run python scripts/e2e_pathwise.py --feeder $F --site $SITE --margin residual --nseeds $NS --cert --oracle --baselines --lag-dual --td3 --device $DEVICE $SM \
      --save-policies policies/${F}_${SITE} --out $OUT/e2e_${F}_${SITE}_random_residual.json
  run python scripts/e2e_pathwise.py --feeder $F --site $SITE --chrono 2019 --margin residual --nseeds $NS --device $DEVICE $SM --out $OUT/e2e_${F}_${SITE}_chrono2019_residual.json
done; done
# v1 reproduction (legacy init order + inclusive clamp + beta_res 0.5): keeps the dead seed (index 2) for the intention-to-treat tables
for F in ieee33 ieee69; do
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin residual --nseeds $NS --legacy-init --ste inclusive --beta-res 0.5 --device $DEVICE $SM --out $OUT/e2e_${F}_jpl_random_residual_v1repro.json
done
# dead-seed diagnosis: first iterations of seed index 2 under both clamp rules
for F in ieee33 ieee69; do
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin residual --diagnose-init 2 --device $DEVICE $SM --out $OUT/diagnose_seed2_${F}.json
done
# pilot (label as pilot): beta_res 0.5 (v1 value) for comparison with the v3 default 1.0
run python scripts/e2e_pathwise.py --feeder ieee33 --site jpl --margin residual --beta-res 0.5 --nseeds $NS --device $DEVICE $SM --out $OUT/e2e_ieee33_jpl_random_residual_beta0.5.json
# ablation of the margin on both feeders (JPL)
for M in none fbase; do for F in ieee33 ieee69; do
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin $M --nseeds $NS --device $DEVICE $SM --out $OUT/e2e_${F}_jpl_random_${M}.json
done; done
# restoration-layer ablation (links the GOR diagnostic to measured cost): train with ray scaling instead of the Cimmino projection
for F in ieee33 ieee69; do
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin residual --restore ray --nseeds $NS --device $DEVICE $SM --out $OUT/e2e_${F}_jpl_random_residual_ray.json
done
# deployment-shift stress test of the certificate: nominal-trained policies (saved above) deployed on a perturbed TRUE grid, calibration NOT repeated.
# (impedance factor, load factor).  no training -> cheap.
for F in ieee33 ieee69; do for SH in "1.3 1.0" "1.45 1.0" "1.6 1.1"; do set -- $SH
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin residual --eval-only --load-policies policies/${F}_jpl --nseeds 3 --cert --cert-seeds 1 --alphas 0.05 \
      --mismatch $1 --load-shift $2 --device $DEVICE $SM --out $OUT/e2e_${F}_jpl_shift${1}_${2}.json
done; done
# cross-feeder transfer WITH target-feeder recalibration (reference tuning, WM training and margin recalibration are done on the target; NOT zero-shot)
run python scripts/e2e_pathwise.py --feeder ieee69 --site jpl --margin residual --eval-only --load-policies policies/ieee33_jpl --nseeds $NS --cert --device $DEVICE $SM --out $OUT/e2e_transfer33to69_jpl.json
# calibration-free variant: margins taken from the 33-bus source run, WM = fbase-only, ACI adapts online
run python scripts/e2e_pathwise.py --feeder ieee69 --site jpl --margin fbase --eval-only --load-policies policies/ieee33_jpl --nseeds $NS --cert --source-margins $OUT/e2e_ieee33_jpl_random_residual.json --device $DEVICE $SM --out $OUT/e2e_transfer33to69_jpl_sourcemargins.json
# measurement-FDI robustness (ASIA CCS positioning; docs/FDI_THREAT_MODEL.md)
for F in ieee33 ieee69; do
  run python scripts/e2e_pathwise.py --feeder $F --site jpl --margin residual --nseeds 3 --fdi --fdi-search $([ "$MODE" = smoke ] && echo 4 || echo 40) --fdi-scope feeder --robust-alpha 0.15 --device $DEVICE $SM --out $OUT/e2e_${F}_jpl_fdi.json
done
run python scripts/gor_diagnostic.py $SM --out $OUT/gor.json
python scripts/aggregate_new.py --dir $OUT --out $OUT/tables
PYTHONPATH=. python scripts/reanalyze_stats.py --dir $OUT --out $OUT/corrected_reanalysis || echo 'reanalysis needs the full JSON schema'
