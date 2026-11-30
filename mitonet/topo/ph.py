"""Persistent homology of a cell's mitochondrial skeleton (Vietoris-Rips filtration on 3D points).

Points: the skeleton nodes plus points every `step` um along each branch (branches approximated by straight segments
between their end nodes). Within a piece consecutive points are <= step apart, so in the H0 diagram every piece
appears as one bar that dies only when the radius bridges the gap to another piece: H0 deaths above `step` measure how
far apart the mitochondrial pieces are. H1 bars are loops in space at the scale where they open and close (network
cycles, and rings formed by nearby pieces).

    pts = skeleton_points(pos, edge_index)                 # um
    dgms = rips_diagrams(pts, max_edge=4.0)               # {0: (n, 2), 1: (m, 2)}, deaths of infinite bars = inf
    vec, names = feature_vector(dgms, max_edge=4.0)       # fixed-length summaries

H0 is computed on all points (exact, from the 1-skeleton). H1 needs triangles, so it is computed on a voxel-grid
subsample (`h1_grid` um) to keep the complex small.
"""

from __future__ import annotations

import numpy as np

LIFETIME_THRESHOLDS = (0.5, 1.0, 2.0)


def skeleton_points(pos: np.ndarray, edge_index: np.ndarray, step: float = 0.5) -> np.ndarray:
    """Nodes + interpolated points along every undirected edge (self-loops skipped)."""
    pos = np.asarray(pos, float)
    u, v = np.asarray(edge_index)
    keep = u < v
    u, v = u[keep], v[keep]
    out = [pos]
    if len(u):
        a, b = pos[u], pos[v]
        L = np.linalg.norm(b - a, axis=1)
        k = np.maximum(np.ceil(L / step).astype(int) - 1, 0)  # interior points per edge
        if k.sum():
            e = np.repeat(np.arange(len(u)), k)
            j = np.concatenate([np.arange(1, n + 1) for n in k if n]) if k.any() else np.array([], int)
            t = (j / (k[e] + 1))[:, None]
            out.append(a[e] + t * (b[e] - a[e]))
    return np.concatenate(out)


def grid_subsample(pts: np.ndarray, size: float) -> np.ndarray:
    """One point (the mean) per occupied voxel of side `size`."""
    if size <= 0 or len(pts) == 0:
        return pts
    key = np.floor(pts / size).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    out = np.zeros((n, 3))
    np.add.at(out, inv, pts)
    return out / np.bincount(inv, minlength=n)[:, None]


def rips_diagrams(pts: np.ndarray, max_edge: float = 4.0, h1_grid: float = 0.75, max_h1_points: int = 1500) -> dict:
    import gudhi

    dg = {}
    # H0 on every point: a 1-dimensional Rips complex is enough
    st = gudhi.RipsComplex(points=pts, max_edge_length=max_edge).create_simplex_tree(max_dimension=1)
    st.compute_persistence(persistence_dim_max=False)
    dg[0] = np.array(st.persistence_intervals_in_dimension(0)).reshape(-1, 2)
    # H1 on a voxel-grid subsample (triangles needed)
    q = grid_subsample(pts, h1_grid)
    if len(q) > max_h1_points:
        q = q[np.random.default_rng(0).choice(len(q), max_h1_points, replace=False)]
    st = gudhi.RipsComplex(points=q, max_edge_length=max_edge).create_simplex_tree(max_dimension=2)
    st.compute_persistence(persistence_dim_max=False)
    dg[1] = np.array(st.persistence_intervals_in_dimension(1)).reshape(-1, 2)
    return dg


def _stats(bars: np.ndarray, prefix: str, max_edge: float) -> dict:
    fin = bars[np.isfinite(bars[:, 1])] if len(bars) else np.zeros((0, 2))
    life = fin[:, 1] - fin[:, 0]
    out = {f"{prefix}_n_infinite": float(len(bars) - len(fin)), f"{prefix}_n": float(len(fin))}
    if len(life) == 0:
        life = np.zeros(1)
        fin = np.zeros((1, 2))
    p = life / life.sum() if life.sum() > 0 else np.full(len(life), 1 / len(life))
    out.update({
        f"{prefix}_total": float(life.sum()), f"{prefix}_max": float(life.max()), f"{prefix}_mean": float(life.mean()),
        f"{prefix}_std": float(life.std()), f"{prefix}_q50": float(np.quantile(life, 0.5)), f"{prefix}_q90": float(np.quantile(life, 0.9)),
        f"{prefix}_entropy": float(-(p * np.log(p + 1e-12)).sum()),
        f"{prefix}_birth_mean": float(fin[:, 0].mean()), f"{prefix}_death_mean": float(fin[:, 1].mean()),
        **{f"{prefix}_n_life_gt{t:g}": float((life > t).sum()) for t in LIFETIME_THRESHOLDS},
    })
    return out


def betti_curve(bars: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Number of bars alive at each radius (birth <= r < death)."""
    if len(bars) == 0:
        return np.zeros(len(radii))
    b, d = bars[:, 0][:, None], bars[:, 1][:, None]
    return ((b <= radii) & (radii < d)).sum(0).astype(float)


def feature_vector(dgms: dict, max_edge: float = 4.0, n_radii: int = 16) -> tuple[np.ndarray, list[str]]:
    """Summary statistics per homology dimension + Betti curves sampled at n_radii radii in (0, max_edge]."""
    feats = {}
    for k, bars in dgms.items():
        feats.update(_stats(bars, f"H{k}", max_edge))
    radii = np.linspace(max_edge / n_radii, max_edge, n_radii)
    for k, bars in dgms.items():
        for r, c in zip(radii, betti_curve(bars, radii)):
            feats[f"H{k}_betti_r{r:.2f}"] = float(c)
    return np.array(list(feats.values())), list(feats)


def cell_features(pos, edge_index, step=0.5, max_edge=4.0, h1_grid=0.75, normalise=False):
    """Diagrams + features of one cell. normalise=True rescales points by the skeleton's RMS radius first
    (removes overall size; radii are then in units of that radius)."""
    pts = skeleton_points(pos, edge_index, step)
    scale = 1.0
    if normalise:
        scale = float(np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean()))
        pts = pts / scale
    dgms = rips_diagrams(pts, max_edge, h1_grid / scale)
    vec, names = feature_vector(dgms, max_edge)
    return dgms, vec, names, len(pts), scale
