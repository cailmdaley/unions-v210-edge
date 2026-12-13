#!/bin/bash
#SBATCH --account=def-sfabbro_cpu
#SBATCH --job-name=twin-onept
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --output=/scratch/cdaley/v2-1-0-edge/mock-twins/logs/%x-%A_%a.log
# sbatch --array=1-10 onept.sbatch <onept.py args after the seed>
# e.g. --placements 52 --pixels 87 --out p87   |   --placements 10 --out all
D=/project/def-sfabbro/cdaley/unions/code/unions-v210-edge/scorecard/mocks
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$D/run.sh onept.py /project/def-sfabbro/cdaley/unions/data/v2.x/v2.0.0 $SLURM_ARRAY_TASK_ID "$@"
