"""DeepSets on skeleton nodes (Zaheer et al. 2017): every node is encoded on its own, with no message passing, then
the set is pooled. A control for what the connectivity adds.

    pieces=False (pure bag):  phi(x_i) for every node -> [sum || max] over the cell -> rho -> classes
    pieces=True:              phi(x_i) -> PieceReadout (mean || max per piece -> MLP -> sum over pieces) -> rho
                              (knows which piece each node belongs to: that is connectivity information)
Sum pooling keeps the number of nodes, so the model can count; BatchNorm on the pooled vector keeps it in range. Edges and edge features are never read.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import scatter

from .readout import PieceReadout


class FlatReadout(nn.Module):
    """nodes -> cell: [sum || max] (sum keeps counts)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.out_dim = 2 * hidden

    def forward(self, h, data):
        batch = data.batch if getattr(data, "batch", None) is not None else torch.zeros(h.shape[0], dtype=torch.long, device=h.device)
        n = int(batch.max()) + 1 if batch.numel() else 1
        return torch.cat([scatter(h, batch, 0, dim_size=n, reduce="sum"), scatter(h, batch, 0, dim_size=n, reduce="max")], 1)


class DeepSets(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, layers: int = 2, dropout: float = 0.2, pieces: bool = False):
        super().__init__()
        self.dropout = dropout

        # phi, layer 1: in_dim -> hidden (per node, no neighbours)
        self.phi1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)

        # phi, layers 2..L: hidden -> hidden (residual)
        self.phi_hidden = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers - 1))
        self.bn_hidden = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers - 1))

        # Readout: pure bag (sum || max = 2 * hidden) or via pieces (hidden)
        self.readout = PieceReadout(hidden, "sum", True) if pieces else FlatReadout(hidden)

        # Pooled sums over ~400 nodes are large: BatchNorm rescales each dimension across the batch, which keeps
        # relative differences (counts) while keeping logits in range
        self.bn_pool = nn.BatchNorm1d(self.readout.out_dim)

        # rho: readout -> hidden / 2 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, hidden // 2)
        self.lin2 = nn.Linear(hidden // 2, n_classes)

    def embed(self, data) -> torch.Tensor:
        x = data.x

        # phi, layer 1
        x = F.elu(self.bn1(self.phi1(x)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # phi, layers 2..L
        for lin, bn in zip(self.phi_hidden, self.bn_hidden):
            x = x + F.elu(bn(lin(x)))
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Pool the set of nodes into one vector per cell
        return self.bn_pool(self.readout(x, data))

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)
        h = F.elu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
