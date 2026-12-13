#!/bin/bash
# Run a scorecard module in the sp_validation container, with the sp_validation
# and shear_psf_leakage edge checkouts on PYTHONPATH:
#   srun --jobid=<id> -n 1 -c 32 scorecard/run.sh scorecard.score --old ... --new ... --out ...
set -euo pipefail
U=${UNIONS:-/project/rrg-kyi/cdaley/unions}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIF=${SCORECARD_SIF:-$U/containers/sp_validation-develop.sif}
module load apptainer >/dev/null 2>&1 || true
export APPTAINERENV_PYTHONPATH=$HERE:${SPV:-$U/code/wt-edge}/src:${SPL:-$U/code/wt-spl-edge}:$U/code/cs_util
export APPTAINERENV_OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export APPTAINERENV_NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export APPTAINERENV_OPENBLAS_NUM_THREADS=8
export APPTAINERENV_MPLBACKEND=Agg
export APPTAINERENV_TMPDIR=${SLURM_TMPDIR:-/tmp}
export APPTAINERENV_UNIONS=$U
exec apptainer exec --bind /project,/scratch,/home "$SIF" python -u -m "$@"
