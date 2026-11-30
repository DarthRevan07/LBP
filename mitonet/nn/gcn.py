"""GCN (Kipf & Welling 2017) for cell-graph classification. Edges are weighted by 1 / branch length,
so nodes joined by short branches exchange more."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv

from .readout import PieceReadout, edge_weight_from_attr


class GCN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, layers: int = 3, dropout: float = 0.3,
                 weighted: bool = True, cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        self.dropout = dropout
        self.weighted = weighted

        # Layer 1: Input dim = in_dim -> hidden
        self.conv1 = GCNConv(in_channels=in_dim, out_channels=hidden)

        # Layers 2..L: hidden -> hidden
        self.hidden_convs = nn.ModuleList(GCNConv(in_channels=hidden, out_channels=hidden) for _ in range(layers - 1))

        # Readout: nodes -> pieces -> cell (hidden-dim cell embedding)
        self.readout = PieceReadout(hidden, cell_pool, pieces)

        # Classifier: cell embedding -> hidden / 2 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, hidden // 2)
        self.lin2 = nn.Linear(hidden // 2, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        edge_weight = edge_weight_from_attr(data) if self.weighted else None

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)

        # Layers 2..L (residual)
        for conv in self.hidden_convs:
            h = F.dropout(x, p=self.dropout, training=self.training)
            x = x + F.relu(conv(h, edge_index, edge_weight))

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)

def __init__():
    from torch_geometric.data import Data

    edge_index = torch.tensor([[0, 1 ,1 , 2],
                              [1, 0, 2, 1]], dtype = torch.long)
    