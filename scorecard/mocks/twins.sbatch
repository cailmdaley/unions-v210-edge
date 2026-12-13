#!/bin/bash
#SBATCH --account=def-sfabbro_cpu
#SBATCH --job-name=twin-paint
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --output=/scratch/cdaley/v2-1-0-edge/mock-twins/logs/%x-%A_%a.log
# sbatch --array=1-10 twins.sbatch <patch_dir> <name> [placements]
# Paints sky ${SLURM_ARRAY_TASK_ID} on the patch.
D=/project/def-sfabbro/cdaley/unions/code/unions-v210-edge/scorecard/mocks
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
seed=$SLURM_ARRAY_TASK_ID
[ -e /scratch/cdaley/v2-1-0-edge/mock-twins/twins/$2/sky_$(printf %04d $seed).npz ] && exit 0
$D/run.sh twins.py paint $1 $2 $seed --placements ${3:-40}
