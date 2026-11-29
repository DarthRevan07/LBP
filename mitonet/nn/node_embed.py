"""Learned node embeddings from spatial coordinates + node descriptors (approach ii, input stage).

Each node's position in the cell frame (nucleus at the origin, long axis first, scaled by cell radius;
Data.coords) is lifted with random Fourier features (Tancik et al. 2020), so a small MLP can represent
sharp spatial patterns such as "next to the nucleus" or "at the cell tip". The node descriptors chosen in
the config (Data.x: width, degree, branch lengths, ...) go through their own linear layer. Both are
concatenated and mixed into one embedding per node, trained end to end with the GNN on top.

    coords (3) -> [sin(2pi B c), cos(2pi B c)] (2F) --\
                                                       concat -> MLP -> node embedding (out_dim)
    descriptors (D) -> Linear -> D' -----------------/
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class FourierCoords(nn.Module):
    def __init__(self, n_freq: int = 16, scale: float = 2.0, learnable: bool = False, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(3, n_freq, generator=g) * scale
        self.B = nn.Parameter(B, requires_grad=learnable)
        self.out_dim = 2 * n_freq

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        p = 2 * math.pi * c @ self.B
        return torch.cat([torch.sin(p), torch.cos(p)], dim=-1)


class NodeEmbedder(nn.Module):
    def __init__(self, feat_dim: int, out_dim: int = 64, use_coords: bool = True, n_freq: int = 16,
                 freq_scale: float = 2.0, learn_freq: bool = False, dropout: float = 0.1):
        super().__init__()
        self.use_coords, self.use_feats, self.dropout = use_coords, feat_dim > 0, dropout
        assert use_coords or feat_dim > 0, "node embedding needs coordinates and/or descriptors"
        d = 0

        # Coordinates: 3 -> 2 * n_freq Fourier features
        if use_coords:
            self.fourier = FourierCoords(n_freq, freq_scale, learn_freq)
            d += self.fourier.out_dim

        # Descriptors: feat_dim -> out_dim
        if self.use_feats:
            self.lin_feat = nn.Linear(feat_dim, out_dim)
            d += out_dim

        # Mix: d -> out_dim -> out_dim
        self.lin1 = nn.Linear(d, out_dim)
        self.lin2 = nn.Linear(out_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, data) -> torch.Tensor:
        parts = []
        if self.use_coords:
            parts.append(self.fourier(data.coords))
        if self.use_feats:
            parts.append(F.relu(self.lin_feat(data.x)))
        h = torch.cat(parts, dim=-1)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class EmbedThenGNN(nn.Module):
    """NodeEmbedder -> any cell-graph model that reads data.x (GCN, GAT, ...)."""

    def __init__(self, embedder: NodeEmbedder, gnn: nn.Module):
        super().__init__()
        self.embedder, self.gnn = embedder, gnn

    def _with_embedding(self, data):
        d = data.clone()
        d.x = self.embedder(data)
        return d

    def embed(self, data) -> torch.Tensor:
        return self.gnn.embed(self._with_embedding(data))

    def forward(self, data) -> torch.Tensor:
        return self.gnn(self._with_embedding(data))
