#!/bin/bash
#SBATCH --account=def-sfabbro_cpu
#SBATCH --job-name=twin-measure
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --output=/scratch/cdaley/v2-1-0-edge/mock-twins/logs/%x-%A_%a.log
# sbatch --array=0-39 measure.sbatch <patch_dir> <name> <variant>
# Task i measures placements 10*(i%4) .. +9 of sky i/4+1 (40 placements a sky).
D=/project/def-sfabbro/cdaley/unions/code/unions-v210-edge/scorecard/mocks
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
i=$SLURM_ARRAY_TASK_ID
$D/run.sh measure_twins.py $1 $2 $((i / 4 + 1)) $3 --first $((10 * (i % 4))) --count 10
