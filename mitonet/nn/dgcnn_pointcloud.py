"""DGCNN for point clouds (Wang, Sun, Liu, Sarma, Bronstein & Solomon, ACM TOG 2019).

EdgeConv on a k-nearest-neighbour graph that is rebuilt from the current features at every layer
("dynamic" graph): layer 1 links points close in space, later layers link points with similar
learned features, so far-apart pieces of similar shape can exchange messages.

    x_i' = max_{j in kNN(i)} h([x_i, x_j - x_i])

Layers 64-64-128-256 -> concat -> 1024 -> global max || mean -> 512 -> 256 -> classes (paper sizes). kNN comes from torch_cluster directly; PyG 2.8's DynamicEdgeConv wrapper would also need
pyg-lib.

Input: a PyG Data/Batch with `pos` [N, 3] (um) and optionally `x` [N, F] per-point features. Two point
sources for a cell:
  * skeleton graph nodes (Data.pos from mitonet.graphs.to_pyg, x = node features), or
  * points sampled from the mitochondrial mask: sample_mask_points(mask, vox, n).
DGCNN is not rotation invariant: centre and align clouds with normalize_cloud(), and train with
random_rotate_z() (cells lie on glass, so z is meaningful and only the in-plane angle is arbitrary).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torch_cluster
from torch import nn
from torch_geometric.nn import MLP, EdgeConv
from torch_geometric.utils import scatter


class DynamicEdgeConv(nn.Module):
    """EdgeConv with the kNN graph recomputed from the input features (no self-loops), per graph in the batch."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 20):
        super().__init__()
        self.k = k
        self.conv = EdgeConv(MLP([2 * in_dim, out_dim, out_dim], act="leaky_relu", act_kwargs={"negative_slope": 0.2}),
                             aggr="max")

    def forward(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        ei = torch_cluster.knn_graph(h, self.k, batch, loop=False, flow="source_to_target")
        return self.conv(h, ei)


class DGCNNPointCloud(nn.Module):
    def __init__(self, n_classes: int, in_feats: int = 0, k: int = 20, dropout: float = 0.5, use_pos: bool = True):
        super().__init__()
        self.dropout = dropout
        self.use_pos = use_pos
        d = (3 if use_pos else 0) + in_feats
        assert d > 0, "need positions and/or point features"

        # EdgeConv 1: kNN in input space, d -> 64
        self.conv1 = DynamicEdgeConv(d, 64, k)

        # EdgeConv 2: kNN in feature space, 64 -> 64
        self.conv2 = DynamicEdgeConv(64, 64, k)

        # EdgeConv 3: 64 -> 128
        self.conv3 = DynamicEdgeConv(64, 128, k)

        # EdgeConv 4: 128 -> 256
        self.conv4 = DynamicEdgeConv(128, 256, k)

        # Point embedding: concat(64 + 64 + 128 + 256 = 512) -> 1024
        self.lin_emb = nn.Linear(512, 1024)
        self.bn_emb = nn.BatchNorm1d(1024)
        self.out_dim = 2048  # global max || mean

        # Classifier: 2048 -> 512 -> 256 -> n_classes
        self.lin1 = nn.Linear(2048, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.lin2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.lin3 = nn.Linear(256, n_classes)

    def embed(self, data) -> torch.Tensor:
        pos = data.pos
        batch = data.batch if getattr(data, "batch", None) is not None else pos.new_zeros(pos.size(0), dtype=torch.long)
        n_graphs = int(batch.max()) + 1

        # Input: positions and/or per-point features
        parts = ([pos] if self.use_pos else []) + ([data.x] if getattr(data, "x", None) is not None else [])
        x = torch.cat(parts, dim=-1)

        # EdgeConv layers (graph rebuilt from the current features in each)
        x1 = self.conv1(x, batch)
        x2 = self.conv2(x1, batch)
        x3 = self.conv3(x2, batch)
        x4 = self.conv4(x3, batch)

        # Point embedding
        x = torch.cat([x1, x2, x3, x4], dim=-1)
        x = F.leaky_relu(self.bn_emb(self.lin_emb(x)), 0.2)

        # Global max || mean pooling -> one vector per cell
        x_max = scatter(x, batch, 0, dim_size=n_graphs, reduce="max")
        x_mean = scatter(x, batch, 0, dim_size=n_graphs, reduce="mean")
        return torch.cat([x_max, x_mean], dim=-1)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.leaky_relu(self.bn1(self.lin1(h)), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.leaky_relu(self.bn2(self.lin2(h)), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin3(h)


# --------------------------------------------------------------------------------------- point clouds
def sample_mask_points(mask: np.ndarray, vox: float, n: int = 2048, seed: int = 0, jitter: bool = True) -> np.ndarray:
    """n points (um, z y x) drawn uniformly from the foreground voxels, with sub-voxel jitter.
    Samples with replacement when the mask has fewer than n voxels."""
    idx = np.argwhere(mask)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(idx), n, replace=len(idx) < n)
    pts = idx[pick].astype(np.float32)
    if jitter:
        pts += rng.uniform(-0.5, 0.5, pts.shape).astype(np.float32)
    return pts * vox


def normalize_cloud(pos: np.ndarray, centre: np.ndarray | None = None, scale: float | None = None,
                    align_xy: bool = True) -> np.ndarray:
    """Centre (on `centre`, e.g. the nucleus centroid, else the cloud mean), rotate the lateral (y, x)
    plane onto its principal axes, and divide by `scale` (default: RMS lateral radius). z stays z."""
    p = pos - (pos.mean(0) if centre is None else centre)
    if align_xy and len(p) > 2:
        _, vecs = np.linalg.eigh(np.cov(p[:, 1:].T))
        p[:, 1:] = p[:, 1:] @ vecs[:, ::-1]
    s = scale if scale is not None else float(np.sqrt((p[:, 1:] ** 2).sum(1).mean())) or 1.0
    return (p / s).astype(np.float32)


def random_rotate_z(pos: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random in-plane rotation (about the optical axis, column 0 = z) and random lateral flip."""
    t = torch.rand((), generator=generator) * 2 * torch.pi
    c, s = torch.cos(t), torch.sin(t)
    R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(pos)
    if torch.rand((), generator=generator) < 0.5:
        R = R @ torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=pos.dtype)
    out = pos.clone()
    out[:, 1:] = pos[:, 1:] @ R.T
    return out
