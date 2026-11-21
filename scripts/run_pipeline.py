"""Driver: one subcommand per stage, each reading the previous stage's files from disk.

    python scripts/run_pipeline.py graphs   --source allen  --manifest data/allen/manifest_subset.csv --out data/graphs/allen
    python scripts/run_pipeline.py graphs   --source yeast  --in data/yeast_viana2020 --out data/graphs/yeast
    python scripts/run_pipeline.py graphs   --source nellie --in data/nellie/yeast_3d_mitochondria.ome.tif --out data/graphs/nellie
    python scripts/run_pipeline.py simulate --out data/graphs/sim
    python scripts/run_pipeline.py features --graphs data/graphs/* --out results/features.parquet
    python scripts/run_pipeline.py embed    --graphs data/graphs/* --out results/embeddings
    python scripts/run_pipeline.py analyze  --emb results/embeddings --out results/analysis

Hints
-----
* argparse with subparsers is enough; load configs/default.yaml with `yaml.safe_load`.
* Cache every stage: pickle the list of MitoGraphs per source (or one .npz per cell)
  so that re-running embed does not re-skeletonise 300 cells.
* Run the skeletonisation with `concurrent.futures.ProcessPoolExecutor` -- it is
  embarrassingly parallel and the slowest step on the Allen data.
* Write the git commit hash and the config into every results folder.
"""

if __name__ == "__main__":
    raise NotImplementedError
