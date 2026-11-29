"""Cache every node-feature group for every cell and the 3 distinct graphs (one per blur k; connectivity
does not change the skeleton). One TIFF read per cell gives the context frame.

    .lbp/bin/python scripts/build_node_feats.py --n-jobs 8          # resumable
    .lbp/bin/python scripts/build_node_feats.py --limit 20          # quick check

Writes outputs/learn/node_feats/<cell_id>.parquet: node_id, k, then "<group>__<feature>" columns.
Experiments slice it with mitonet.node_feats.select(table, FEATURE_SETS[...]).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.degrade import VOXEL_UM  # noqa: E402
from mitonet.graphs import load_graph  # noqa: E402
from mitonet.io import load_allen_crop_seg  # noqa: E402
from mitonet.node_feats import ALL_GROUPS, build_node_features  # noqa: E402
from mitonet.node_feats.context import cell_frame  # noqa: E402

GRAPH_SETTINGS = {1.0: "k1_t0.5_s1_c26_m0_struct", 1.4: "k1.4_t0.5_s1_c26_m0_struct", 2.0: "k2_t0.5_s1_c26_m0_struct"}


def one(cell_id: int, shards: Path, tif: Path, out: Path) -> float:
    t0 = time.perf_counter()
    masks, _ = load_allen_crop_seg(tif, return_all=True)
    frame = cell_frame(masks, VOXEL_UM)
    parts = []
    for k, sid in GRAPH_SETTINGS.items():
        nodes, edges = load_graph(shards, cell_id, sid)
        if not len(nodes):
            continue
        f = build_node_features(nodes, edges, ALL_GROUPS, frame=frame)
        parts.append(pd.concat([nodes[["node_id"]].assign(k=k), f], axis=1))
    tmp = out / f"{cell_id}.parquet.part"
    pd.concat(parts, ignore_index=True).to_parquet(tmp, index=False)
    tmp.rename(out / f"{cell_id}.parquet")
    return time.perf_counter() - t0


def main(argv=None):
    import yaml
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(ROOT / "outputs/sweep/shards"))
    ap.add_argument("--out", default=str(ROOT / "outputs/learn/node_feats"))
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    shards, out = Path(a.shards), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tifs = {int(p.name.split("_")[0]): p for p in (ROOT / cfg["paths"]["downloads"]).glob("*.ome.tif")}
    todo = [int(p.name.split(".")[0]) for p in sorted(shards.glob("*.graph_cells.parquet"))]
    todo = [c for c in todo if c in tifs and not (out / f"{c}.parquet").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} cells to featurise", flush=True)
    secs = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(one)(c, shards, tifs[c], out) for c in todo)
    if secs:
        print(f"mean {sum(secs) / len(secs):.1f} s/cell")


if __name__ == "__main__":
    main()
