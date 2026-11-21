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
    raise NotImplementedError


def betti_numbers(g: MitoGraph) -> tuple[int, int]:
    """(beta_0, beta_1) of the network as a 1-complex: beta_0 = #components, beta_1 = E - V + beta_0.

    Self-loops and parallel edges each contribute to beta_1. Hint: `nx.number_connected_components`.
    """
    raise NotImplementedError


def scalar_features(g: MitoGraph) -> dict[str, float]:
    """The classical MitoGraph/Viana-style summaries, all in physical units.

    Required keys (tests check them):
      n_tips, n_junctions, beta0, beta1, total_length_um,
      giant_frac          -- length fraction in the largest component,
      mean_edge_length_um, cv_edge_length,
      tips_per_um, junctions_per_um  -- densities, so cells of different mass are comparable.

    Note: n_tips and n_junctions are degree-1 and degree>=3 node counts AFTER simplify.
    """
    raise NotImplementedError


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
