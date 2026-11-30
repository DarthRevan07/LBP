"""Per-cell table: component statistics (cells shard) + skeleton-graph metrics (graph_cells shard).

Feature sets:
  size        V_cell, V_mito only: what a classifier gets from cell size alone
  components  number and size distribution of mitochondrial pieces
  graph       skeleton topology: junctions, tips, cycles, lengths, widths
  topo        components + graph (no absolute volumes): the main baseline
  all         topo + size
  mito        topo + mitochondrial volume: everything measured from the mitochondria alone (no cell volume)
Counts and lengths are log1p-transformed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mitonet.graphs.dataset import R0_SETTING, STAGES

SIZE = ["V_cell_um3", "V_mito_um3"]
COMPONENTS = ["n_comp", "n_comp_above_psf", "largest_share", "vw_mean_vol_um3", "N_eff"]
GRAPH = ["n_junction", "n_tip", "total_length_um", "junctions_per_um", "tip_fraction", "cycle_rank",
         "cycle_rank_per_um3", "mean_branch_length_um", "mean_width_um", "largest_cc_length_share", "n_graph_cc"]
LOG = {"V_cell_um3", "V_mito_um3", "n_comp", "n_comp_above_psf", "vw_mean_vol_um3", "N_eff", "n_junction", "n_tip",
       "total_length_um", "cycle_rank", "n_graph_cc"}
FEATURE_SETS = {"size": SIZE, "components": COMPONENTS, "graph": GRAPH, "topo": COMPONENTS + GRAPH,
                "all": SIZE + COMPONENTS + GRAPH, "mito": ["V_mito_um3"] + COMPONENTS + GRAPH}


def build_table(shard_dir: str | Path, setting_id: str = R0_SETTING) -> pd.DataFrame:
    """One row per cell with a graph shard: cell_id, stage, y (index in STAGES), fov_id, features."""
    shard_dir = Path(shard_dir)
    rows = []
    for p in sorted(shard_dir.glob("*.graph_cells.parquet")):
        cid = p.name.split(".")[0]
        g = pd.read_parquet(p)
        c = pd.read_parquet(shard_dir / f"{cid}.cells.parquet")
        rows.append(c.merge(g, on=["cell_id", "setting_id"], how="left").query("setting_id == @setting_id"))
    t = pd.concat(rows, ignore_index=True)
    t["y"] = t.stage.map({s: i for i, s in enumerate(STAGES)})
    return t


def matrix(table: pd.DataFrame, features: list[str]) -> np.ndarray:
    X = table[features].astype(float).copy()
    for c in X.columns.intersection(list(LOG)):
        X[c] = np.log1p(X[c])
    return X.to_numpy()
