# UNIONS v2.1.0-edge campaign

Run the improved ShapePipe stack on real ~50 deg² patches on the five Alliance
clusters (Fir, Nibi, Narval, Rorqual, Trillium), score each patch against
v2.0.1 on the same sky, and iterate until the known catalogue issues are
shown solved on data vectors. Orchestrated from the felt fiber
`unions/v2-1-0-run` (pando).

| directory | holds |
|---|---|
| `stacks/` | one YAML per numbered stack: the `edge` commits of every repo, the container image, the ShapePipe config. A catalogue row traces to exactly one of these. |
| `clusters/` | one env file per cluster: paths, Slurm accounts, node shape, shard size. |
| `patches/` | one directory per patch: `tiles.txt`, the tile→exposure manifest, which cluster runs it. |
| `kit/` | stage, run, submit and collect scripts; identical on every cluster, all cluster differences come from `clusters/<name>.env`. |
| `scorecard/` | the patch scorecard (old vs new on the same sky) and the mock-twin measurement. |
| `results/<stack>/<patch>/` | small products only: scorecard JSON, cost JSON, figures. Catalogues stay on the clusters and on Fir. |

This repository is public. Never commit catalogues, pixels, credentials, or anything read from the blind file.
