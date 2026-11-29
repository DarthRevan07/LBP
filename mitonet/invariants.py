"""Baseline: handcrafted, exactly S_n-invariant graph descriptors.

A learned embedding only counts as a contribution if it carries information these
features don't. Your particle-physics audit showed what happens without this rung of the
ladder; build it first.

Everything here must be invariant to node relabelling (tested), and every
feature except those explicitly using `pos` must be invariant to rigid motions of the cell.
"""

from __future__ import annotations

import numpy as np

from .types import MitoGraph


def to_networkx(g: MitoGraph):
    """MitoGraph -> networkx.MultiGraph with edge attributes `length`, `width`.

    Use MultiGraph, not Graph: Graph silently drops parallel edges and so changes beta_1.
    """
    import networkx as nx

    G = nx.MultiGraph()
    G.add_nodes_from(range(g.n_nodes))
    w = g.edge_width if g.edge_width is not None else np.full(g.n_edges, np.nan)
    for (u, v), length, width in zip(g.edges, g.edge_length, w):
        G.add_edge(int(u), int(v), length=float(length), width=float(width))
    return G


def betti_numbers(g: MitoGraph) -> tuple[int, int]:
    """(beta_0, beta_1) of the network as a 1-complex: beta_0 = #components, beta_1 = E - V + beta_0.

    Self-loops and parallel edges each contribute to beta_1. Hint: `nx.number_connected_components`.
    """
    b0 = _n_components(g)
    return b0, g.n_edges - g.n_nodes + b0


def _component_of(g: MitoGraph) -> np.ndarray:
    """Component index of every node (union-find on the edge list; isolated nodes are their own component)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = g.n_nodes
    if n == 0:
        return np.zeros(0, int)
    e = np.asarray(g.edges, int).reshape(-1, 2)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def _n_components(g: MitoGraph) -> int:
    return int(_component_of(g).max() + 1) if g.n_nodes else 0


def scalar_features(g: MitoGraph) -> dict[str, float]:
    """The classical MitoGraph/Viana-style summaries, all in physical units.

    Required keys (tests check them):
      n_tips, n_junctions, beta0, beta1, total_length_um,
      giant_frac          -- length fraction in the largest component,
      mean_edge_length_um, cv_edge_length,
      tips_per_um, junctions_per_um  -- densities, so cells of different mass are comparable.

    Note: n_tips and n_junctions are degree-1 and degree>=3 node counts AFTER simplify.
    """
    deg = np.bincount(np.asarray(g.edges, int).ravel(), minlength=g.n_nodes)  # a self-loop counts 2
    b0, b1 = betti_numbers(g)
    L = np.asarray(g.edge_length, float)
    total = float(L.sum())
    comp = _component_of(g)
    if g.n_edges:
        per_comp = np.bincount(comp[np.asarray(g.edges)[:, 0]], weights=L, minlength=b0)
        giant = float(per_comp.max() / total) if total > 0 else np.nan
        mean_l = float(L.mean())
        cv = float(L.std() / mean_l) if mean_l > 0 else np.nan
    else:
        giant = mean_l = cv = np.nan
    n_tips, n_junc = int((deg == 1).sum()), int((deg >= 3).sum())
    return {"n_tips": n_tips, "n_junctions": n_junc, "beta0": b0, "beta1": b1, "total_length_um": total,
            "giant_frac": giant, "mean_edge_length_um": mean_l, "cv_edge_length": cv,
            "tips_per_um": n_tips / total if total > 0 else np.nan,
            "junctions_per_um": n_junc / total if total > 0 else np.nan}


def laplacian_spectrum(g: MitoGraph, normalized: bool = True) -> np.ndarray:
    """Eigenvalues (ascending) of the (normalized) graph Laplacian of the multigraph.

    Convention for multigraphs: A_ij = number of edges between i and j; a self-loop adds
    2 to A_ii and 2 to deg(i). Then L = D - A, and L_norm = I - D^{-1/2} A D^{-1/2}.
    Normalized eigenvalues lie in [0, 2]; the multiplicity of 0 equals beta_0.

    Hints: build A with `np.add.at`; use `np.linalg.eigvalsh` (symmetric). Graphs here are
    small (< ~2000 nodes); for larger ones use `scipy.sparse.linalg.eigsh` for the low end only.
    """
    raise NotImplementedError


def heat_trace_signature(eigvals: np.ndarray, ts: np.ndarray, normalization: str | None = "empty") -> np.ndarray:
    """NetLSD-style heat trace h(t) = sum_k exp(-t lambda_k), evaluated at each t in ts.

    h(0) = n, and h(t) -> beta_0 as t -> infinity. normalization="empty" divides by n
    (the empty graph's trace), which removes the trivial size dependence; None returns the raw
    trace (the tests use it). Tsitsulin et al.
    2018 also give a "complete" normalisation -- implement both, compare.
    Because h depends only on the spectrum it is exactly permutation-invariant, but cospectral
    non-isomorphic graphs collide. Note that limitation in the write-up.
    """
    raise NotImplementedError


def feature_vector(g: MitoGraph, ts: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Concatenate scalar_features + log heat-trace signature into one vector, with names.

    Default ts = np.logspace(-2, 2, 32). Return (vector, names) so plots and probes are labelled.
    """
    raise NotImplementedError
