#!/usr/bin/env bash
# One-click runner for the TSG paper's remaining experiments.
#   chmod +x run_all.sh && ./run_all.sh            # full run (GPU if available)
#   SMOKE=1 ./run_all.sh                           # ~15 min plumbing check, results are NOT meaningful
# Optional environment variables:
#   EXPS="fixrerun tariff lag deptrain unmet refine"   experiments to run (default: all six, in priority order)
#   WORLDS="ieee33_jpl ieee69_jpl ieee33_caltech ieee69_caltech"
#   NSEEDS=10   DEVICE=cuda|cpu   THREADS=2   USE_SYSTEM_PYTHON=1 (skip venv creation)
# Runs are resumable: re-run the same command after an interruption and finished jobs are skipped.
set -u
cd "$(dirname "$0")"
EXPS="${EXPS:-fixrerun tariff lag deptrain unmet refine}"
WORLDS="${WORLDS:-ieee33_jpl ieee69_jpl ieee33_caltech ieee69_caltech}"
NSEEDS="${NSEEDS:-10}"
THREADS="${THREADS:-2}"
OUT="results/gpu_exp"
LOG="run_all.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== TSG experiments  $(date)  host=$(hostname) ==="

# ---- 1. Python environment -------------------------------------------------
if [ "${USE_SYSTEM_PYTHON:-0}" = "1" ]; then
  PY=python3
else
  command -v python3 >/dev/null || { echo "ERROR: python3 (3.9+) not found"; exit 1; }
  if [ ! -x .venv/bin/python ]; then
    echo "[setup] creating .venv"; python3 -m venv .venv || { echo "ERROR: python3-venv missing (sudo apt install python3-venv)"; exit 1; }
  fi
  PY=.venv/bin/python
  if ! $PY -c "import torch, numpy, scipy" 2>/dev/null; then
    echo "[setup] installing requirements (several minutes, ~2-3 GB for CUDA torch)"
    $PY -m pip install --upgrade pip >/dev/null
    $PY -m pip install -r requirements.txt || { echo "ERROR: pip install failed"; exit 1; }
  fi
fi

# ---- 2. Device -------------------------------------------------------------
if [ -z "${DEVICE:-}" ]; then
  if $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then DEVICE=cuda; else DEVICE=cpu; fi
fi
echo "[setup] device=$DEVICE  $($PY -c 'import torch;print("torch",torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-gpu")')"
[ "$DEVICE" = "cpu" ] && echo "[warn] CPU only: the full run will take days. Consider EXPS=\"tariff\" WORLDS=\"ieee33_jpl ieee33_caltech\" NSEEDS=3."

# ---- 3. Preflight ----------------------------------------------------------
echo "[check] unit test"
$PY -m pytest tests -q 2>&1 | tail -2 || true

# ---- 4. Experiments --------------------------------------------------------
EXTRA=""
[ "${SMOKE:-0}" = "1" ] && EXTRA="--smoke" && OUT="results/gpu_exp_smoke" && echo "[smoke] plumbing check only"
START=$(date +%s)
for e in $EXPS; do
  echo; echo "=== experiment: $e  ($(date)) ==="
  $PY scripts/run_gpu_experiments.py --exp "$e" --worlds $WORLDS --device "$DEVICE" --nseeds "$NSEEDS" \
      --threads "$THREADS" --out "$OUT" $EXTRA
  echo "[done] $e  elapsed $(( ($(date +%s)-START)/60 )) min"
done

# ---- 5. Summary and packaging ---------------------------------------------
$PY scripts/summarise_gpu_experiments.py "$OUT" || true
ZIP="results_to_send_back$( [ "${SMOKE:-0}" = "1" ] && echo _SMOKE ).zip"
cp "$LOG" "$OUT/run_all.log" 2>/dev/null
$PY - <<PYEOF
import shutil
shutil.make_archive("${ZIP%.zip}", "zip", ".", "$OUT")
PYEOF
echo; echo "=== FINISHED $(date). Please send back: $ZIP  (and $OUT/SUMMARY.txt) ==="
