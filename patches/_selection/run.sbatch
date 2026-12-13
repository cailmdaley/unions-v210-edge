#!/bin/bash
#SBATCH --account=rrg-kyi_cpu
#SBATCH --ntasks=1
#SBATCH --output=/project/rrg-kyi/cdaley/unions/analyses/v2-1-0-edge/patches/_selection/logs/%x-%j.out
# Usage: sbatch -J <name> -c <cpus> --mem=<mem> -t <time> run.sbatch <script.py> <output.npz>
set -euo pipefail
AP=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.3.5/bin/apptainer
export APPTAINERENV_OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
D=/project/rrg-kyi/cdaley/unions/analyses/v2-1-0-edge/patches/_selection
$AP exec -B /project,/scratch,/home /project/rrg-kyi/cdaley/unions/analyses/mock-ensemble-tomo/inputs/containers/sp_validation-ddd58fe0.sif \
  python -u $D/$1 $D/$2
