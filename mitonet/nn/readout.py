"""Shared pieces for every cell-graph model: piece-aware readout and the classifier wrapper.

A cell graph is a forest of mitochondrial pieces (Data.comp = piece id per node). Readout pools
nodes -> pieces (mean || max), then pieces -> cell (attention, mean, max or sum). Any node encoder
that maps (data) -> node embeddings [N, hidden] plugs into CellGraphClassifier.

Batches: PyG does not offset `comp` when collating, so global piece ids are rebuilt from (batch, comp).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import MLP, AttentionalAggregation
from torch_geometric.utils import scatter


def piece_index(data) -> torch.Tensor:
    """Global piece id per node, unique across the graphs of a batch."""
    batch = data.batch if getattr(data, "batch", None) is not None else torch.zeros_like(data.comp)
    key = batch * (int(data.comp.max()) + 1 if data.comp.numel() else 1) + data.comp
    return torch.unique(key, return_inverse=True)[1], batch


class PieceReadout(nn.Module):
    """nodes -> pieces (mean || max) -> cell. `pieces=False` pools nodes straight to the cell."""

    def __init__(self, hidden: int, cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        self.pieces, self.cell_pool = pieces, cell_pool
        d = 2 * hidden
        self.piece_mlp = MLP([d, hidden, hidden], norm=None) if pieces else None
        self.out_dim = hidden if pieces else d
        if cell_pool == "attention":
            self.att = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(self.out_dim, 1)))

    def forward(self, h: torch.Tensor, data) -> torch.Tensor:
        pid, batch = piece_index(data)
        n_graphs = int(batch.max()) + 1 if batch.numel() else 1
        if self.pieces:
            p = torch.cat([scatter(h, pid, 0, reduce="mean"), scatter(h, pid, 0, reduce="max")], 1)
            p = self.piece_mlp(p)
            pbatch = scatter(batch, pid, 0, reduce="max")  # graph of each piece
        else:
            p = torch.cat([scatter(h, batch, 0, dim_size=n_graphs, reduce="mean"),
                           scatter(h, batch, 0, dim_size=n_graphs, reduce="max")], 1)
            return p
        if self.cell_pool == "attention":
            return self.att(p, pbatch, dim_size=n_graphs)
        return scatter(p, pbatch, 0, dim_size=n_graphs, reduce=self.cell_pool)


class CellGraphClassifier(nn.Module):
    """encoder (node embeddings) -> PieceReadout -> MLP head.

    forward(data) -> logits [B, n_classes]; embed(data) -> cell embedding [B, readout.out_dim]
    (the representation for self-supervised objectives / linear probes)."""

    def __init__(self, encoder: nn.Module, hidden: int, n_classes: int, cell_pool="attention", pieces=True, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        self.readout = PieceReadout(hidden, cell_pool, pieces)
        self.head = MLP([self.readout.out_dim, hidden, n_classes], dropout=dropout, norm=None)

    def embed(self, data) -> torch.Tensor:
        return self.readout(self.encoder(data), data)

    def forward(self, data) -> torch.Tensor:
        return self.head(self.embed(data))


def edge_weight_from_attr(data, col: int = 0) -> torch.Tensor | None:
    """Scalar edge weight for GCN-style layers: 1 / branch length (edge_attr[:, 0] is log1p length)."""
    ea = getattr(data, "edge_attr", None)
    if ea is None:
        return None
    return 1.0 / torch.expm1(ea[:, col]).clamp_min(0.05)
