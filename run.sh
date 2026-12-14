#!/usr/bin/env bash
# One entry point for Slurm clusters (D60; adapted from the aleatoric_luck launcher). See launch/README.md.
#   bash run.sh slurm --profile bmrc --account ACCOUNT --cohort hrs --nodes 2 --dry-run
set -euo pipefail
SCRIPT_DIR="${BASH_SOURCE[0]%/*}"
[ "$SCRIPT_DIR" != "${BASH_SOURCE[0]}" ] || SCRIPT_DIR=.
ROOT="$(cd "$SCRIPT_DIR" && pwd)"
PROFILE=""; UPDATE=0; PREVIEW=0; ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --profile) [ "$#" -ge 2 ] || { echo '--profile needs a name' >&2; exit 2; }; PROFILE="$2"; ARGS+=("$1" "$2"); shift 2 ;;
    --update) UPDATE=1; shift ;;
    --dry-run|-h|--help) PREVIEW=1; ARGS+=("$1"); shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
unset PYTHON_MODULE PI_PARTITION PI_CONSTRAINT PI_MAX_TIME PI_QOS PI_SLURM_QUERY_INTERVAL PI_OFFLINE_COMPUTE
if [ -n "$PROFILE" ]; then
  [[ "$PROFILE" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid profile name: $PROFILE" >&2; exit 2; }
  PROFILE_FILE="$ROOT/launch/profiles/$PROFILE.sh"
  [ -f "$PROFILE_FILE" ] || { echo "Profile does not exist: $PROFILE_FILE" >&2; exit 2; }
  source "$PROFILE_FILE"
fi
cd "$ROOT"
if [ "$UPDATE" = 1 ] && [ "$PREVIEW" = 0 ]; then
  BRANCH="$(git branch --show-current)"
  [ -n "$BRANCH" ] || { echo 'Update requires a checked-out branch, not a detached HEAD.' >&2; exit 2; }
  [ -z "$(git status --porcelain)" ] || { echo 'Update refused: worktree has changes.' >&2; exit 2; }
  git pull --ff-only origin "$BRANCH"
  exec bash "$ROOT/run.sh" "${ARGS[@]}"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PSEUDO_IMAGE_THREADS=1
BOOTSTRAP="${PI_BOOTSTRAP_PYTHON:-python3}"
command -v "$BOOTSTRAP" >/dev/null 2>&1 || BOOTSTRAP=python
if [ -n "${PI_OFFLINE_COMPUTE:-}" ] && [ "$PREVIEW" = 0 ]; then
  # Wheels downloaded here must match the Python the compute nodes load.
  module purge
  module load "$PYTHON_MODULE"
  hash -r
  BOOTSTRAP=python3
fi
bootstrap_compatible() {
  "$BOOTSTRAP" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)' >/dev/null 2>&1
}
# A preview skips installation and submission, but still needs a supported parser.
if ! bootstrap_compatible; then
  if [ -n "${PYTHON_MODULE:-}" ] && [ -z "${PI_BOOTSTRAP_PYTHON:-}" ] && command -v module >/dev/null 2>&1; then
    module purge
    module load "$PYTHON_MODULE"
    hash -r
    BOOTSTRAP=python3
    command -v "$BOOTSTRAP" >/dev/null 2>&1 || BOOTSTRAP=python
  fi
  bootstrap_compatible || { echo 'Python 3.11-3.14 required on the login node; load the site Python module or set PI_BOOTSTRAP_PYTHON.' >&2; exit 2; }
fi
exec "$BOOTSTRAP" "$ROOT/launch/experiment.py" "${ARGS[@]}"
