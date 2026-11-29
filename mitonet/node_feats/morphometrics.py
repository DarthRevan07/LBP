"""Classical node descriptors of a mitochondrial skeleton graph, computed from the node and edge tables.

Groups (column prefix = group name):
  local     degree / tip / junction / isolated flags, node width, incident branch length, width, tortuosity
            (MitoGraph: Rafelski 2012, Viana 2015; MiNA: Valente 2017)
  topology  piece size and length share, on-cycle flag, length-weighted betweenness and harmonic closeness
            within the piece, eccentricity, geodesic distance to the nearest tip / junction
            (network analyses of mitochondria: Sukhorukov 2012; Viana 2020; Chustecki 2021)
  density   skeleton nodes and skeleton length within 1 and 2 um (Euclidean): local crowding
  rwse      random-walk return probabilities diag(P^t), t = 1..8 (structural encoding, Dwivedi 2022)

Distances use branch length (um). Every feature is rotation- and translation-invariant.
Lengths enter as log1p; scaling to unit variance happens at training time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

BETWEENNESS_SAMPLES = 256  # pivots for approximate betweenness in pieces larger than this


def _incidence(n, e):
    """Per node: sum, count, min, max of an edge quantity over incident edges (self-loop counts twice)."""
    idx = np.concatenate([e.u.to_numpy(), e.v.to_numpy()])

    def agg(val):
        val = np.concatenate([val, val])
        ok = np.isfinite(val)
        s = np.bincount(idx[ok], val[ok], minlength=n)
        c = np.bincount(idx[ok], minlength=n)
        mx = np.full(n, np.nan)
        mn = np.full(n, np.nan)
        np.fmax.at(mx, idx[ok], val[ok])
        np.fmin.at(mn, idx[ok], val[ok])
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / c, mn, mx
    return agg


def local(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    n = len(nodes)
    deg = nodes.degree.to_numpy()
    agg = _incidence(n, edges)
    L_mean, L_min, L_max = agg(edges.length_um.to_numpy())
    W_mean, _, _ = agg(edges.mean_width_um.to_numpy())
    T_mean, _, _ = agg(edges.tortuosity.to_numpy())
    loop = np.zeros(n, bool)
    loop[edges.u[edges.u == edges.v].to_numpy()] = True
    out = pd.DataFrame({
        "degree": np.minimum(deg, 6),
        "is_tip": deg == 1, "is_junction": deg >= 3, "is_isolated": deg == 0, "has_self_loop": loop,
        "width_um": nodes.width.to_numpy(),
        "edge_len_mean": np.log1p(L_mean), "edge_len_min": np.log1p(L_min), "edge_len_max": np.log1p(L_max),
        "edge_width_mean": W_mean, "tortuosity_mean": T_mean,
    })
    return _fill(out, {"width_um": np.nanmedian(nodes.width) if n else 0.0, "tortuosity_mean": 1.0})


def topology(nodes: pd.DataFrame, edges: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    n = len(nodes)
    u, v, L = edges.u.to_numpy(), edges.v.to_numpy(), edges.length_um.to_numpy()
    deg = nodes.degree.to_numpy()
    # simple weighted graph: shortest parallel edge, no self-loops
    keep = u != v
    a = _sym_min(u[keep], v[keep], L[keep], n)
    nc, comp = connected_components(a, directed=False)
    comp_n = np.bincount(comp, minlength=nc)
    comp_len = np.bincount(comp[u], L, minlength=nc)  # includes self-loops
    tot = comp_len.sum()
    comp_edges = np.bincount(comp[u], minlength=nc)
    comp_cyc = comp_edges - comp_n + 1

    on_cycle = _on_cycle(n, u, v)
    btw = np.zeros(n)
    close = np.zeros(n)
    ecc = np.zeros(n)
    rng = np.random.default_rng(seed)
    for c in np.flatnonzero(comp_n > 1):
        idx = np.flatnonzero(comp == c)
        sub = a[idx][:, idx]
        m = len(idx)
        piv = idx if m <= BETWEENNESS_SAMPLES else rng.choice(idx, BETWEENNESS_SAMPLES, replace=False)
        loc = np.searchsorted(idx, piv)
        D, pred = dijkstra(sub, directed=False, indices=loc, return_predecessors=True)
        with np.errstate(divide="ignore"):
            H = np.where(D > 0, 1 / D, 0).sum(1)
        close[piv] = H / (m - 1)
        ecc[piv] = D.max(1) / max(D.max(), 1e-9)
        btw[idx] = _betweenness_from_sources(D, pred) * (m / len(loc)) / max((m - 1) * (m - 2), 1)
        if len(loc) < m:  # closeness / eccentricity for non-pivots: from the pivot distance matrix
            rest = np.setdiff1d(np.arange(m), loc)
            Dr = D[:, rest].T
            with np.errstate(divide="ignore"):
                close[idx[rest]] = np.where(Dr > 0, 1 / Dr, 0).mean(1) * m / (m - 1)
            ecc[idx[rest]] = Dr.max(1) / max(D.max(), 1e-9)

    def nearest(mask):
        src = np.flatnonzero(mask)
        if not src.size:
            return np.full(n, np.nan)
        d = dijkstra(a, directed=False, indices=src, min_only=True)
        return np.where(np.isfinite(d), d, np.nan)

    out = pd.DataFrame({
        "piece_nodes": np.log1p(comp_n[comp]), "piece_len": np.log1p(comp_len[comp]),
        "piece_len_share": comp_len[comp] / tot if tot > 0 else 0.0, "piece_cycles": comp_cyc[comp],
        "on_cycle": on_cycle, "betweenness": btw, "harmonic_closeness": np.log1p(close), "eccentricity": ecc,
        "dist_to_tip": np.log1p(nearest(deg == 1)), "dist_to_junction": np.log1p(nearest(deg >= 3)),
    })
    big = np.log1p(np.nanmax([out.dist_to_tip.max(), out.dist_to_junction.max(), 0]) if n else 0) + 1
    return _fill(out, {"dist_to_tip": big, "dist_to_junction": big})


def density(nodes: pd.DataFrame, edges: pd.DataFrame, radii=(1.0, 2.0)) -> pd.DataFrame:
    pos = nodes[["z", "y", "x"]].to_numpy()
    tree = cKDTree(pos)
    mid = (pos[edges.u] + pos[edges.v]) / 2 if len(edges) else np.zeros((0, 3))
    etree = cKDTree(mid) if len(mid) else None
    L = edges.length_um.to_numpy()
    out = {}
    for r in radii:
        out[f"nodes_{r:g}um"] = np.log1p([len(x) - 1 for x in tree.query_ball_point(pos, r)])
        out[f"length_{r:g}um"] = np.log1p([L[x].sum() for x in etree.query_ball_point(pos, r)]) if etree else 0.0
    return pd.DataFrame(out)


def rwse(nodes: pd.DataFrame, edges: pd.DataFrame, steps: int = 8) -> pd.DataFrame:
    """Return probabilities of a simple random walk (self-loops count as one step back to the node)."""
    n = len(nodes)
    u, v = edges.u.to_numpy(), edges.v.to_numpy()
    A = sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    A = (A + A.T).tocsr()  # self-loop -> weight 2, consistent with degree
    d = np.asarray(A.sum(1)).ravel()
    P = sparse.diags(np.where(d > 0, 1 / np.maximum(d, 1e-12), 0)) @ A
    out = np.zeros((n, steps))
    # diag(P^t) via repeated sparse products restricted to each piece's nodes: P^t stays block diagonal
    Pt = sparse.identity(n, format="csr")
    for t in range(steps):
        Pt = Pt @ P
        out[:, t] = Pt.diagonal()
    out[d == 0] = 1.0  # isolated node: walker stays put
    return pd.DataFrame(out, columns=[f"p{t + 1}" for t in range(steps)])


GROUPS = {"local": local, "topology": topology, "density": density, "rwse": rwse}


# ---------------------------------------------------------------------------------------------- helpers
def _sym_min(u, v, w, n):
    """Symmetric CSR with the minimum weight over parallel edges."""
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    df = pd.DataFrame({"a": lo, "b": hi, "w": w}).groupby(["a", "b"], sort=False).w.min().reset_index()
    a, b, w = df.a.to_numpy(), df.b.to_numpy(), df.w.to_numpy()
    w = np.maximum(w, 1e-6)  # zero lengths would read as missing edges in csgraph
    return sparse.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()


def _on_cycle(n, u, v) -> np.ndarray:
    """Node lies on a cycle: incident to a self-loop, a parallel edge, or a non-bridge edge."""
    import networkx as nx

    on = np.zeros(n, bool)
    on[u[u == v]] = True
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    pairs = pd.Series(1, index=pd.MultiIndex.from_arrays([lo, hi])).groupby(level=[0, 1]).size()
    par = set(pairs[pairs > 1].index)
    for a, b in par:
        on[[a, b]] = True
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((a, b) for a, b in zip(lo, hi) if a != b)
    bridges = {tuple(sorted(e)) for e in nx.bridges(G)}
    for a, b in G.edges():
        if (min(a, b), max(a, b)) not in bridges:
            on[[a, b]] = True
    return on


def _betweenness_from_sources(D, pred) -> np.ndarray:
    """Brandes-style dependency accumulation over one shortest-path tree per source (ties broken by
    the tree; exact for trees, which most pieces are). Unnormalised, ordered pairs."""
    S, m = D.shape
    bc = np.zeros(m)
    for s in range(S):
        order = np.argsort(-D[s])
        delta = np.zeros(m)
        p = pred[s]
        for w in order:
            if not np.isfinite(D[s, w]) or p[w] < 0:
                continue
            delta[p[w]] += 1 + delta[w]
        src = np.flatnonzero(D[s] == 0)
        delta[src] = 0
        bc += delta
    return bc


def _fill(df: pd.DataFrame, values: dict) -> pd.DataFrame:
    df = df.astype(float)
    for k, val in values.items():
        df[k] = df[k].fillna(val)
    return df.fillna(0.0)
