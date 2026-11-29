"""GAT (Velickovic et al. 2018) for cell-graph classification. Attention also sees the edge features
(log length, width, tortuosity, self-loop flag)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv

from .readout import PieceReadout


class GAT(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, layers: int = 3, heads: int = 8,
                 edge_dim: int | None = 4, dropout: float = 0.4, cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.dropout = dropout
        self.edge_dim = edge_dim

        # Layer 1: Input dim = in_dim -> heads attention heads * (hidden / heads) features = hidden output dim
        self.conv1 = GATConv(in_channels=in_dim, out_channels=hidden // heads, heads=heads, edge_dim=edge_dim,
                             dropout=dropout)

        # Layers 2..L: hidden -> heads * (hidden / heads) = hidden
        self.hidden_convs = nn.ModuleList(
            GATConv(in_channels=hidden, out_channels=hidden // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
            for _ in range(layers - 1))

        # Readout: nodes -> pieces -> cell (hidden-dim cell embedding)
        self.readout = PieceReadout(hidden, cell_pool, pieces)

        # Classifier: cell embedding -> hidden / 2 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, hidden // 2)
        self.lin2 = nn.Linear(hidden // 2, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        edge_attr = data.edge_attr if self.edge_dim else None

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index, edge_attr)
        x = F.elu(x)

        # Layers 2..L (residual)
        for conv in self.hidden_convs:
            h = F.dropout(x, p=self.dropout, training=self.training)
            x = x + F.elu(conv(h, edge_index, edge_attr))

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
