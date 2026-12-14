#!/usr/bin/env bash
# OPTIONAL targeted extension (needs supervisor approval, per the research handout): matched-seed baselines.  Re-uses the 10 trained proposed policies
# (policies/<feeder>_<site>, --load-policies --eval-only) and trains 10 seeds of every Lagrangian variant and of TD3, then evaluates them through the same QP.
#   DEVICE=cuda bash scripts/run_matched_baselines.sh          # ~ baseline stage of run_new_experiments.sh x (10/3) per world; run the 4 worlds in parallel on separate GPUs
#   then:  python scripts/make_ieee_v3_tables.py --dir docs/study_new/full_cuda --matched docs/study_new/matched --out docs/paper_ieee/generated
set -euo pipefail
DEVICE=${DEVICE:-cpu}; OUT=${OUT:-docs/study_new/matched}; mkdir -p "$OUT"; export PYTHONPATH=.
WORLDS=${WORLDS:-"ieee33:jpl ieee69:jpl ieee33:caltech ieee69:caltech"}
for W in $WORLDS; do F=${W%%:*}; S=${W##*:}
  python scripts/e2e_pathwise.py --feeder $F --site $S --margin residual --nseeds 10 --baselines --lag-dual --td3 --baseline-seeds 10 --td3-seeds 10 --td3-episodes 60 \
    --load-policies policies/${F}_${S} --eval-only --device $DEVICE --out $OUT/e2e_${F}_${S}_random_matched.json 2>&1 | tee $OUT/log_${F}_${S}.txt
done
echo "done -> $OUT ; regenerate the tables with --matched $OUT"
