"""GraphSAGE (Hamilton et al. 2017) for cell-graph classification: every node concatenates its own state with the
mean of its neighbours' states (no attention, no edge features). Same layout as GAT: residual layers, then
nodes -> pieces -> cell readout, then a two-layer classifier."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from .readout import PieceReadout


class GraphSAGE(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, layers: int = 2, aggr: str = "mean",
                 dropout: float = 0.2, cell_pool: str = "sum", pieces: bool = True):
        super().__init__()
        self.dropout = dropout

        # Layer 1: in_dim -> hidden (root weight keeps the node's own state separate from the neighbour mean)
        self.conv1 = SAGEConv(in_dim, hidden, aggr=aggr)

        # Layers 2..L: hidden -> hidden (residual)
        self.hidden_convs = nn.ModuleList(SAGEConv(hidden, hidden, aggr=aggr) for _ in range(layers - 1))

        # Readout: nodes -> pieces -> cell
        self.readout = PieceReadout(hidden, cell_pool, pieces)

        # Classifier: cell embedding -> hidden / 2 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, hidden // 2)
        self.lin2 = nn.Linear(hidden // 2, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))

        # Layers 2..L (residual)
        for conv in self.hidden_convs:
            h = F.dropout(x, p=self.dropout, training=self.training)
            x = x + F.elu(conv(h, edge_index))

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
