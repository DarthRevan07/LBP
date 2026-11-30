"""Views of one cell graph for self-supervised training.

A stored cell is a dict per resolution setting (k = 1, 1.4, 2) holding the raw skeleton graph:
    pos (n, 3) um, coords (n, 3) cell frame, static (n, 8) node features that do not depend on the graph
    around the node (width, self-loop flag, 6 context features), edges u, v, length, width, tortuosity.
cfg["inputs"] = "mito" (default) uses only mitochondrial information: 6 node features (4 recomputed on the view +
width + self-loop) and coordinates in the network's own frame. "full" adds the 6 nucleus / membrane context features
and the nucleus-centred cell frame.
Nodes are tips (~58%) and junctions (~40%); every edge is a whole branch (median ~1 um). There are almost no
degree-2 chain nodes, so node removal acts on tips (missed small protrusions) or, as an ablation, on any node.

make_view(cell, rng, cfg) draws one view:
  1. resolution: one of the stored settings;
  2. node removal of a fraction p of all nodes. Mode "tips" (default): tips with their terminal branch, so
     pieces and cycles survive. Mode "drop": any node with its edges (cutting at a junction = fake fission);
  3. node features that depend on incident edges (degree, mean edge length / width / tortuosity) recomputed on
     the view, so nothing describes the graph before removal;
  4. node mask: a fraction q of nodes marked; the encoder replaces their whole input (features + coordinates)
     by a learned token, so they must be inferred from neighbours;
  5. random rotation about z + lateral flip of the cell-frame coordinates.
"""

from __future__ import annotations

import numpy as np

STATIC = ["width_um", "has_self_loop", "d_nuc_um", "d_mem_um", "height", "axis1", "axis2", "dr_nuc"]
DYNAMIC = ["degree", "edge_len_mean", "edge_width_mean", "tortuosity_mean"]
CONTEXT = STATIC[2:]  # from the nucleus (DNA) and membrane segmentations
NODE_FEATURES = DYNAMIC + STATIC  # 12, inputs: full
MITO_FEATURES = DYNAMIC + STATIC[:2]  # 6, inputs: mito (default): nothing from the nucleus or membrane


def node_features(inputs: str = "mito") -> list[str]:
    return MITO_FEATURES if inputs == "mito" else NODE_FEATURES


def mito_frame(pos: np.ndarray) -> np.ndarray:
    """Coordinates from the mitochondria alone: origin at the skeleton centroid, lateral axes along the principal
    axes of its own (y, x) spread, divided by its RMS lateral radius (same as scripts/train_gnn.py)."""
    c = pos - pos.mean(0)
    lat = c[:, 1:]
    if len(pos) > 2:
        lat = lat @ np.linalg.svd(lat - lat.mean(0), full_matrices=False)[2].T
    r = max(float(np.sqrt((lat ** 2).sum(1).mean())), 1e-3)
    return np.c_[c[:, :1], lat] / r
EDGE_FEATURES = ["log1p_length", "width", "tortuosity", "self_loop"]


# ----------------------------------------------------------------------------- views (training time)
def _drop_tips(rec: dict, p: float, rng):
    """Remove ~p * n tip nodes with their terminal branch, choosing only tips attached to a junction (degree >= 3),
    so no piece disappears or splits: the number of pieces and the cycle rank are exactly those of the cell. A
    junction left with two branches becomes a pass-through node. Capped by the number of such tips."""
    n = len(rec["pos"])
    u, v = rec["u"], rec["v"]
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    tip_edge = (deg[u] == 1) ^ (deg[v] == 1)                      # exactly one end is a tip
    tip = np.where(deg[u] == 1, u, v)[tip_edge]
    other = np.where(deg[u] == 1, v, u)[tip_edge]
    cand = np.unique(tip[deg[other] >= 3])
    keep = np.ones(n, bool)
    if p > 0 and len(cand):
        drop = rng.choice(cand, min(int(round(p * n)), len(cand)), replace=False)
        # two tips on the same junction of degree 3 would leave it degree 1: fine (it becomes a tip), never 0
        keep[drop] = False
    ok = keep[u] & keep[v]
    return keep, u[ok], v[ok], rec["length"][ok], np.c_[rec["ewidth"][ok], rec["tort"][ok]]


def _drop(rec: dict, p: float, rng):
    n = len(rec["pos"])
    keep = np.ones(n, bool)
    if p > 0 and n > 2:
        keep[rng.choice(n, min(int(round(p * n)), n - 1), replace=False)] = False
    ok = keep[rec["u"]] & keep[rec["v"]]
    return keep, rec["u"][ok], rec["v"][ok], rec["length"][ok], np.c_[rec["ewidth"][ok], rec["tort"][ok]]


def _components(n, u, v):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    a = sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    return connected_components(a, directed=False)[1]


def make_view(cell: dict, rng: np.random.Generator, cfg: dict, setting: str | None = None):
    """One augmented view of a stored cell as a PyG Data (x standardised later by the collate step)."""
    import torch
    from torch_geometric.data import Data

    settings = cfg.get("settings") or list(cell["settings"])
    s = setting or settings[rng.integers(len(settings))]
    rec = cell["settings"][s]
    p = float(rng.choice(cfg.get("node_removal", [0.0]))) if setting is None else 0.0
    mode = cfg.get("removal_mode", "tips")
    keep, u, v, length, wt = (_drop_tips if mode == "tips" else _drop)(rec, p, rng)

    # relabel kept nodes 0..n'-1
    new_id = np.full(len(keep), -1, np.int64)
    new_id[keep] = np.arange(keep.sum())
    u, v = new_id[u], new_id[v]
    n = int(keep.sum())
    width = np.where(np.isfinite(wt[:, 0]), wt[:, 0], np.nanmedian(rec["ewidth"]))
    tort = np.nan_to_num(wt[:, 1], nan=1.0)
    loop = u == v

    # node features that depend on incident edges, recomputed on the view
    idx = np.concatenate([u, v])
    cnt = np.bincount(idx, minlength=n).astype(float)

    def inc_mean(val):
        return np.divide(np.bincount(idx, np.concatenate([val, val]), minlength=n), cnt, out=np.zeros(n), where=cnt > 0)

    dyn = np.c_[np.minimum(cnt, 6), np.log1p(inc_mean(length)), inc_mean(width), np.where(cnt > 0, inc_mean(tort), 1.0)]
    static = rec["static"][keep].copy()
    static[:, 1] = np.bincount(u[loop], minlength=n) > 0  # has_self_loop
    mito_only = cfg.get("inputs", "mito") == "mito"
    if mito_only:
        static = static[:, :2]  # width, self-loop: drop the 6 nucleus / membrane context features
    x = np.c_[dyn, static].astype(np.float32)

    # mito: coordinates in the surviving network's own frame; full: nucleus-centred cell frame
    coords = mito_frame(rec["pos"][keep].astype(float)) if mito_only else rec["coords"][keep].copy()
    if setting is None and cfg.get("rotate", True):
        th = rng.uniform(0, 2 * np.pi)
        a1, a2 = coords[:, 1], coords[:, 2] * (-1 if rng.random() < 0.5 else 1)
        coords = np.c_[coords[:, 0], np.cos(th) * a1 - np.sin(th) * a2, np.sin(th) * a1 + np.cos(th) * a2]
    q = float(rng.choice(cfg.get("feature_mask", [0.0]))) if setting is None else 0.0
    mask = np.zeros(n, bool)
    if q > 0 and n:
        mask[rng.choice(n, max(1, int(round(q * n))), replace=False)] = True

    ei = np.concatenate([np.stack([u, v]), np.stack([v[~loop], u[~loop]])], 1)
    ea = np.c_[np.log1p(length), width, tort, loop].astype(np.float32)
    ea = np.concatenate([ea, ea[~loop]])
    return Data(x=torch.from_numpy(x), coords=torch.from_numpy(coords.astype(np.float32)),
                edge_index=torch.from_numpy(ei.astype(np.int64)), edge_attr=torch.from_numpy(ea),
                comp=torch.from_numpy(_components(n, u, v).astype(np.int64)), mask=torch.from_numpy(mask),
                x_target=torch.from_numpy(x.copy()), num_nodes=n)
