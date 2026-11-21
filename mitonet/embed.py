"""Stage 2: MitoGraph -> continuous embedding z in R^d.

Two encoders, one objective, one benchmark. Read the expressivity note first, because it
determines what features you must feed in.

Expressivity note (this belongs in the write-up)
-------------------------------------------------
After `simplify_graph`, a mitochondrial network's core consists of degree-3 junctions, so it
is close to a CUBIC graph, plus degree-1 tips. A message-passing GNN with sum aggregation
is at most as powerful as 1-WL colour refinement (Xu et al. 2019), and 1-WL gives the same
colouring to all regular graphs of equal size and degree. Concretely, with constant node
features GIN maps the triangular prism (K3 x K2) and K_{3,3} to the SAME embedding, although
one has triangles and the other is bipartite. `tests/test_embed.py` checks this.
What breaks the tie in practice is the EDGE LENGTHS (and widths). So use GINEConv with
edge_attr = (log length, width), not GINConv on topology alone. Topology-only results are
expressivity-limited by construction.

Invariance: features must be invariant under node relabelling (automatic for MPNN + sum
pooling) and under rotations of the cell. So do NOT feed raw `pos`. Feed lengths, widths,
degrees, and optionally distances to the cell centroid / nucleus (rotation-invariant).
"""

from __future__ import annotations

import numpy as np

from .types import MitoGraph


def to_pyg(g: MitoGraph):
    """MitoGraph -> torch_geometric.data.Data(x, edge_index, edge_attr).

    Hints
    -----
    * Undirected -> store both directions: `torch_geometric.utils.to_undirected` duplicates
      edge_attr correctly only if you pass it in (`to_undirected(edge_index, edge_attr)`),
      but it also COALESCES parallel edges, which merges them and breaks beta_1. Build both
      directions manually with `torch.cat([e, e.flip(0)], 1)` instead.
    * x: one-hot of clipped degree {1, 3, >=4} plus a constant 1. Degree is already one 1-WL
      round, but it is cheap and harmless.
    * edge_attr: [log(length_um), width_um or 0, is_self_loop].
    """
    raise NotImplementedError


def build_deepsets_encoder(edge_dim: int, hidden: int = 64, out_dim: int = 32):
    """Deep Sets over the MULTISET OF EDGES: z = rho( sum_e phi(edge_attr_e, deg_u, deg_v) ).

    (deg_u, deg_v) must enter symmetrically -- use (min, max) -- so the edge descriptor
    does not depend on the arbitrary orientation of the edge.
    This is the 'bag of tubules' model: it sees each tubule's local type and size, but
    nothing about how the tubules are connected beyond their endpoint degrees. Include it as a
    baseline: if GINE does not beat it, connectivity adds nothing beyond local statistics.

    Hints: `torch.nn.Sequential` MLPs for phi and rho; `torch_geometric.nn.global_add_pool`
    with an edge-level batch vector `batch[edge_index[0]]`.
    Zaheer et al. 2017: any permutation-invariant continuous set function decomposes this
    way (for sets of bounded size, with sufficiently expressive phi/rho).
    """
    raise NotImplementedError


def build_gine_encoder(node_dim: int, edge_dim: int, hidden: int = 64, out_dim: int = 32, n_layers: int = 4):
    """GINE message passing + sum readout of every layer (jumping knowledge), then a linear head.

    Hints: `torch_geometric.nn.GINEConv(nn=MLP, edge_dim=edge_dim)`, `global_add_pool`.
    Use sum (not mean) pooling: mean pooling cannot count, and counts (#junctions, beta_1) matter.
    Then log-scale or LayerNorm the pooled vector, because sums grow with mitochondrial mass.
    Apple Silicon: PyG runs on `torch.device("mps")` for these ops; set
    `PYTORCH_ENABLE_MPS_FALLBACK=1` for any missing kernel. With graphs of a few hundred
    nodes, CPU is often as fast -- time both before choosing.
    """
    raise NotImplementedError


def augment(data, rng: np.random.Generator, length_jitter: float = 0.1, p_spur: float = 0.05):
    """Nuisance-only augmentations for contrastive training.

    Allowed (they model measurement noise): multiplicative lognormal jitter of edge lengths,
    adding/removing short tip spurs (below the prune threshold), small width noise.
    FORBIDDEN: anything that looks like fission or fusion (cutting an edge, merging tips).
    Those are the signal. If the encoder is trained to be invariant to them it will be
    blind to exactly what you are trying to measure.
    """
    raise NotImplementedError


def train_contrastive(encoder, graphs: list[MitoGraph], epochs: int, batch_size: int, temperature: float = 0.2, device: str = "cpu"):
    """GraphCL-style training (You et al. 2020): two augmented views per graph, NT-Xent loss.

    Hints: a 2-layer projection head on top of the encoder; compute the loss on the head's
    output, but use the encoder's output (pre-head) as the embedding downstream.
    Log the loss; if it plateaus at log(2*batch_size - 1), nothing is being learned -- the
    2024 SCNN failure mode (loss ~ ln 2). Check this before anything else.
    """
    raise NotImplementedError


def embed(encoder, graphs: list[MitoGraph], device: str = "cpu") -> np.ndarray:
    """Return an (n_graphs, d) array of embeddings with the encoder in eval mode under torch.no_grad()."""
    raise NotImplementedError


def linear_probe(Z: np.ndarray, y: np.ndarray, kind: str = "regression", n_splits: int = 5, seed: int = 0) -> dict:
    """The benchmark: how much of y is linearly decodable from Z (cross-validated).

    On simulated data y = (log c1, log c2, N): ground-truth rates. On Allen data
    y = cell_stage or edge/non-edge colony position. Report the same probe for
    invariants.feature_vector, Deep Sets and GINE, with mean +- sd over >= 5 seeds.
    Hints: `sklearn.linear_model.RidgeCV` / `LogisticRegressionCV` inside
    `sklearn.model_selection.cross_val_score`; standardise inside the CV fold (Pipeline).
    For Allen, split by FOV (`GroupKFold` with groups=FOVId), because cells from the
    same field of view are not independent.
    """
    raise NotImplementedError
