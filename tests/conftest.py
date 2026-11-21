"""Shared fixtures. This file is test infrastructure (complete, not a stub)."""

from __future__ import annotations

import numpy as np
import pytest

from mitonet.types import MitoGraph


def make_graph(edges, lengths=None, widths=None, n_nodes=None, pos=None) -> MitoGraph:
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    n = int(edges.max()) + 1 if n_nodes is None else n_nodes
    lengths = np.ones(len(edges)) if lengths is None else np.asarray(lengths, float)
    pos = np.full((n, 3), np.nan) if pos is None else np.asarray(pos, float)
    w = None if widths is None else np.asarray(widths, float)
    return MitoGraph(pos=pos, edges=edges, edge_length=lengths, edge_width=w)


def tube_volume(polylines, shape=(40, 80, 80), voxel_um=0.1, radius_um=0.25) -> np.ndarray:
    """Rasterise tubes of given radius around polylines (coordinates in um, zyx) into a bool volume."""
    zz, yy, xx = np.indices(shape).astype(float) * voxel_um
    P = np.stack([zz, yy, xx], -1).reshape(-1, 3)
    mask = np.zeros(P.shape[0], bool)
    for line in polylines:
        line = np.asarray(line, float)
        for a, b in zip(line[:-1], line[1:]):
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
            mask |= d <= radius_um
    return mask.reshape(shape)


@pytest.fixture
def straight_tube():
    # one tubule, 5 um long, along x
    return tube_volume([[(2.0, 4.0, 1.5), (2.0, 4.0, 6.5)]])


@pytest.fixture
def y_tube():
    # three arms of ~2.5 um meeting at (2, 4, 4)
    c = (2.0, 4.0, 4.0)
    return tube_volume([[c, (2.0, 4.0, 6.5)], [c, (2.0, 1.8, 2.7)], [c, (2.0, 6.2, 2.7)]])


@pytest.fixture
def ring_tube():
    # a closed ring of radius 2 um in the z = 2 plane
    th = np.linspace(0, 2 * np.pi, 49)
    ring = np.stack([np.full_like(th, 2.0), 4.0 + 2.0 * np.sin(th), 4.0 + 2.0 * np.cos(th)], 1)
    return tube_volume([ring])


@pytest.fixture
def prism_and_k33():
    """Two non-isomorphic cubic graphs on 6 nodes that 1-WL cannot distinguish."""
    prism = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
    k33 = [(a, b) for a in (0, 1, 2) for b in (3, 4, 5)]
    return make_graph(prism), make_graph(k33)
