#!/bin/bash
#SBATCH -J sc-patch
#SBATCH -A rrg-kyi_cpu
#SBATCH -t 4:00:00
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -o /scratch/cdaley/v2-1-0-edge/scorecard/logs/%x-%j.log
# Score one stack on one patch against v2.0.1:
#   sbatch scorecard/jobs/patch.sbatch <stack> <patch> [steps]
# steps (default old,new,score): build v2.0.1 on the patch (skipped when it
# exists), build the stack's catalogue from collected/<stack>/<patch>, score
# and draw figures into results/<stack>/<patch>.
set -euo pipefail
STACK=$1 PATCH=$2 STEPS=${3:-old,new,score}
R=/project/rrg-kyi/cdaley/unions/analyses/v2-1-0-edge
V=/scratch/cdaley/v2-1-0-edge
S=$V/calibrated
T=$R/patches/$PATCH/tiles.txt
cd $R
if [[ $STEPS == *old* && ! -f $S/v2.0.1/$PATCH/meta.json ]]; then
  scorecard/run.sh scorecard.catalogues old --tiles $T --out $S/v2.0.1/$PATCH
fi
if [[ $STEPS == *new* ]]; then
  scorecard/run.sh scorecard.catalogues new --tiles $T --runs $V/collected/$STACK/$PATCH --out $S/$STACK/$PATCH
fi
if [[ $STEPS == *score* ]]; then
  scorecard/run.sh scorecard.score --old $S/v2.0.1/$PATCH --new $S/$STACK/$PATCH --out $R/results/$STACK/$PATCH \
    --threads $SLURM_CPUS_PER_TASK --nrot ${NROT:-20}
  scorecard/run.sh scorecard.figures $R/results/$STACK/$PATCH/scorecard.json
fi
