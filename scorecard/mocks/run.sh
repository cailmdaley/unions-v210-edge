#!/bin/bash
# run.sh <script> <args...>: run a script of this directory in the sp_validation
# image on Rorqual, with the campaign repo, the mock-twins sp_validation branch
# and shear_psf_leakage edge on the path.
U=/project/def-sfabbro/cdaley/unions
D=$(cd "$(dirname "$0")" && pwd)
SPV=${SPV:-$U/code/wt-mock-twins}
SPL=${SPL:-$U/code/spl-edge-twins}
REPO=$(cd "$D/../.." && pwd)
module load apptainer >/dev/null 2>&1
N=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
exec apptainer exec --cleanenv --bind /project,/scratch,/lustre09,/lustre10 \
  --env PYTHONPATH=$D:$REPO:$SPV/src:$SPL,NUMBA_NUM_THREADS=$N,OPENBLAS_NUM_THREADS=8,OMP_NUM_THREADS=$N,PYTHONUNBUFFERED=1,MPLBACKEND=Agg,MPLCONFIGDIR=/tmp,MALLOC_ARENA_MAX=4 \
  $U/containers/sp_validation-develop.sif python $D/"$@"
