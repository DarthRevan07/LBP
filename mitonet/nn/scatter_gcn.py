"""Scattering GCN (Min, Wenkel & Wolf, NeurIPS 2020): GCN low-pass channels plus geometric-scattering
band-pass channels, so the model can see differences across scales (e.g. tips vs. junction-rich hubs)
that plain GCN smoothing averages away.

Lazy random walk P = (I + A D^-1) / 2, applied as h <- (h + mean of neighbours) / 2.
Wavelets Psi_j = P^(2^(j-1)) - P^(2^j); a scattering channel is |Psi_j h|^q.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter

from .readout import PieceReadout


def lazy_walk(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    agg = scatter(h[src], dst, 0, dim_size=h.size(0), reduce="mean")
    has = scatter(torch.ones_like(src, dtype=h.dtype), dst, 0, dim_size=h.size(0), reduce="sum") > 0
    return torch.where(has.unsqueeze(1), (h + agg) / 2, h)  # isolated nodes stay put


def wavelets(h: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Psi_1 h, Psi_2 h, Psi_3 h (scales 1-2, 2-4, 4-8 walk steps)."""
    p1 = lazy_walk(h, edge_index)
    p2 = lazy_walk(p1, edge_index)
    p4 = lazy_walk(lazy_walk(p2, edge_index), edge_index)
    p8 = p4
    for _ in range(4):
        p8 = lazy_walk(p8, edge_index)
    return p1 - p2, p2 - p4, p4 - p8


class ScatteringLayer(nn.Module):
    def __init__(self, channels: int, q: float = 1.0):
        super().__init__()
        self.q = q

        # Low-pass channels: 1-hop and 2-hop GCN smoothing (channels -> channels each)
        self.gcn1 = GCNConv(channels, channels)
        self.gcn2 = GCNConv(channels, channels)

        # Mix [low1, low2, band1, band2, band3] = 5 * channels -> channels
        self.mix = nn.Linear(5 * channels, channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Low-pass
        low1 = F.relu(self.gcn1(h, edge_index))
        low2 = F.relu(self.gcn2(low1, edge_index))

        # Band-pass: |Psi_j h|^q
        psi1, psi2, psi3 = wavelets(h, edge_index)
        band1, band2, band3 = psi1.abs().pow(self.q), psi2.abs().pow(self.q), psi3.abs().pow(self.q)

        # Mix all channels, residual connection
        out = self.mix(torch.cat([low1, low2, band1, band2, band3], dim=-1))
        return h + F.relu(self.norm(out))


class ScatterGCN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, dropout: float = 0.3, q: float = 1.0,
                 cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        self.dropout = dropout

        # Input projection: in_dim -> 64
        self.lin_in = nn.Linear(in_dim, 64)

        # Layer 1: 64 -> 64 (2 low-pass + 3 band-pass channels, mixed back to 64)
        self.scatter1 = ScatteringLayer(64, q)

        # Layer 2: 64 -> 64
        self.scatter2 = ScatteringLayer(64, q)

        # Readout: nodes -> pieces -> cell (64-dim cell embedding)
        self.readout = PieceReadout(64, cell_pool, pieces)

        # Classifier: cell embedding -> 64 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, 64)
        self.lin2 = nn.Linear(64, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index

        # Input projection
        x = F.relu(self.lin_in(x))

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.scatter1(x, edge_index)

        # Layer 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.scatter2(x, edge_index)

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
