#!/usr/bin/env bash
# One worker allocation: order the cells not yet done, compute them, finalize once all are done.
# Resource arguments, including account and QoS, are explicit in the launcher.
set -euo pipefail
RUN="${1:?run directory required}"
PYTHON="${2:?shared-environment Python required}"
CHECKOUT="${3:?checkout required}"
PYTHON_MODULE="${4-}"
MAX_CELLS="${5-}"
if [ -n "$PYTHON_MODULE" ]; then
  command -v module >/dev/null 2>&1 || { echo 'module unavailable in batch shell' >&2; exit 2; }
  module purge
  module load "$PYTHON_MODULE"
fi
# The analysis scripts find the repository from the working directory.
cd -- "$CHECKOUT"
export PYTHONPATH="$CHECKOUT/src" PYTHONUNBUFFERED=1
# One thread per fit everywhere (D60): LightGBM's results depend on it, and the plan's hash records it.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PSEUDO_IMAGE_THREADS=1
"$PYTHON" launch/experiment.py check-source --request "$RUN/launch.json"
ATTEMPT="$RUN/attempt-$SLURM_JOB_ID"
"$PYTHON" src/data_analysis/06_rerun.py attempt --run-dir "$RUN" --attempt "$ATTEMPT" ${MAX_CELLS:+--max-cells "$MAX_CELLS"}
# A worker that fails leaves its cell undone; the others go on, and a resumed run computes it again.
srun --kill-on-bad-exit=0 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  "$PYTHON" src/data_analysis/06_rerun.py work --run-dir "$RUN" --attempt "$ATTEMPT"
"$PYTHON" src/data_analysis/06_rerun.py status --run-dir "$RUN"
if [ -z "$MAX_CELLS" ]; then
  # Refuses (and publishes nothing) unless every cell is done: then resume the run.
  "$PYTHON" src/data_analysis/06_rerun.py finalize --run-dir "$RUN"
fi
