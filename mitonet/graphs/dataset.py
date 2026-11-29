"""Read one cell's graph (one sweep setting) from outputs/sweep/shards and convert it for learning.

Shard layout (written by scripts/run_resolution_sweep.py --graphs):
    <id>.cells.parquet        stage, fov_id, volumes, component summaries per setting
    <id>.graph_cells.parquet  graph-level metrics per setting
    <id>.graph_nodes.parquet  node_id, comp_id, z, y, x (um, crop frame), degree, width
    <id>.graph_edges.parquet  u, v, length_um, mean_width_um, tortuosity (NaN for self-loops)

Connectivity (6/18/26) changes component labels only, not the skeleton graph, so for a given k the
three conn settings share nodes and edges.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["M0", "M1M2", "M3", "M4M5", "M6M7_single", "M6M7_complete"]
R0_SETTING = "k1_t0.5_s1_c26_m0_struct"


def list_cells(shard_dir: str | Path) -> pd.DataFrame:
    """cell_id, stage, fov_id, V_cell_um3 for every cell whose graph shard is complete."""
    shard_dir = Path(shard_dir)
    rows = []
    for p in sorted(shard_dir.glob("*.graph_cells.parquet")):
        cid = int(p.name.split(".")[0])
        c = pd.read_parquet(shard_dir / f"{cid}.cells.parquet", columns=["cell_id", "stage", "fov_id", "V_cell_um3"])
        rows.append(c.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def load_graph(shard_dir: str | Path, cell_id: int, setting_id: str = R0_SETTING) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(nodes, edges) of one cell at one setting, node_id = row position (0..n-1)."""
    shard_dir = Path(shard_dir)
    flt = [("setting_id", "==", setting_id)]
    nodes = pd.read_parquet(shard_dir / f"{cell_id}.graph_nodes.parquet", filters=flt)
    edges = pd.read_parquet(shard_dir / f"{cell_id}.graph_edges.parquet", filters=flt)
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    assert (nodes.node_id.to_numpy() == np.arange(len(nodes))).all(), "node ids must be 0..n-1"
    return nodes.drop(columns=["cell_id", "setting_id"]), edges.drop(columns=["cell_id", "setting_id"]).reset_index(drop=True)


def to_pyg(nodes: pd.DataFrame, edges: pd.DataFrame, x: np.ndarray, edge_attr: np.ndarray | None = None,
           y: int | None = None, **graph_attrs):
    """PyG Data: undirected edges stored in both directions (self-loops once), pos in um (z, y, x),
    `comp` = skeleton component of each node (for piece-level pooling)."""
    import torch
    from torch_geometric.data import Data

    u, v = edges.u.to_numpy(), edges.v.to_numpy()
    loop = u == v
    ei = np.concatenate([np.stack([u, v]), np.stack([v[~loop], u[~loop]])], axis=1)
    d = Data(x=torch.as_tensor(np.asarray(x, np.float32)), edge_index=torch.as_tensor(ei, dtype=torch.long),
             pos=torch.tensor(nodes[["z", "y", "x"]].to_numpy(np.float32)),
             comp=torch.as_tensor(_graph_components(len(nodes), u, v), dtype=torch.long))
    if edge_attr is not None:
        ea = np.asarray(edge_attr, np.float32)
        d.edge_attr = torch.as_tensor(np.concatenate([ea, ea[~loop]]))
    if y is not None:
        d.y = torch.tensor([y])
    for k, val in graph_attrs.items():
        setattr(d, k, val)
    return d


def _graph_components(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    return connected_components(a, directed=False)[1]
