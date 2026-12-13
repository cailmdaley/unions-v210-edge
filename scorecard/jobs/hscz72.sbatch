#!/bin/bash
#SBATCH -J sc-hscz72
#SBATCH -A rrg-kyi_cpu
#SBATCH -t 8:00:00
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -o /scratch/cdaley/v2-1-0-edge/scorecard/logs/%x-%j.log
# Build v2.0.1, Wave 2B and Wave 3 catalogues on the blitz's 72 tiles and score
# each wave against v2.0.1. The first argument selects a subset (old,w2b,w3,score).
set -euo pipefail
R=/project/rrg-kyi/cdaley/unions/analyses/v2-1-0-edge
B=/project/rrg-kyi/cdaley/unions/analyses/run2-hscz-blitz/runs
S=/scratch/cdaley/v2-1-0-edge/calibrated
T=$R/patches/hscz72/tiles.txt
STEPS=${1:-old,w2b,w3,score}
cd $R
if [[ $STEPS == *old* ]]; then scorecard/run.sh scorecard.catalogues old --tiles $T --out $S/v2.0.1/hscz72; fi
if [[ $STEPS == *w2b* ]]; then scorecard/run.sh scorecard.catalogues new --tiles $T --runs $B/wave2b_edge_reg_fusion --out $S/wave2b/hscz72; fi
if [[ $STEPS == *w3* ]]; then scorecard/run.sh scorecard.catalogues new --tiles $T --runs $B/wave3_edge_l40_q120 --out $S/wave3/hscz72; fi
if [[ $STEPS == *score* ]]; then
  for w in wave2b wave3; do
    scorecard/run.sh scorecard.score --old $S/v2.0.1/hscz72 --new $S/$w/hscz72 --out $R/results/$w/hscz72 --threads ${SLURM_CPUS_PER_TASK} --nrot ${NROT:-20}
    scorecard/run.sh scorecard.figures $R/results/$w/hscz72/scorecard.json
  done
fi
