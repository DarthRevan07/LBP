"""The one data structure every stage agrees on.

This file is an interface contract, not an implementation: the fields are fixed so
that io/preprocess/simulate all produce the same object and invariants/embed/topology
all consume it. Add fields if you need them; do not rename these.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MitoGraph:
    """A mitochondrial network as an undirected multigraph embedded in R^3.

    Conventions (important for invariance arguments in the write-up):
      * Nodes are junctions (degree >= 3) and tips (degree 1). After
        `preprocess.simplify_graph`, NO node has degree 2, except isolated loops,
        which keep one degree-2 anchor node so the loop is representable.
      * Self-loops and parallel edges are allowed (a loop closing on one junction is a
        self-loop; two tubules joining the same pair of junctions are parallel edges).
        So `edges` is a list of pairs, not a set.
      * All lengths are in micrometres, never voxels.

    Attributes
    ----------
    pos : (n_nodes, 3) float array, node coordinates in um (z, y, x order, matching numpy).
    edges : (n_edges, 2) int array, endpoints of each edge (each tubule segment).
    edge_length : (n_edges,) float, arc length of the tubule along the skeleton (um),
        NOT the Euclidean distance between endpoints.
    edge_width : (n_edges,) float or None, mean tubule diameter (um) if measurable.
    meta : dict, provenance: dataset, cell_id, time index, cell_stage, voxel size, ...
    """

    pos: np.ndarray
    edges: np.ndarray
    edge_length: np.ndarray
    edge_width: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.pos.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])
