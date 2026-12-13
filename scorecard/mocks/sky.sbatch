#!/bin/bash
#SBATCH --account=def-sfabbro_cpu
#SBATCH --job-name=twin-sky
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --output=/scratch/cdaley/v2-1-0-edge/mock-twins/logs/sky-%A_%a.log
# sbatch --array=1-10 sky.sbatch : one GLASS sky per array index.
D=/project/def-sfabbro/cdaley/unions/code/unions-v210-edge/scorecard/mocks
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
seed=${SLURM_ARRAY_TASK_ID}
[ -e /scratch/cdaley/v2-1-0-edge/mock-twins/skies/sky_$(printf %04d $seed).npz ] && exit 0
$D/run.sh twins.py sky $seed
