"""Graph model + per-cell inputs: the GNN's cell vector concatenated with extra cell-level numbers (counts of nodes,
pieces and edges, or the per-cell network descriptors), then a classification head.

    cell vector (GNN readout, d) || data.extras (k)  ->  Linear(d + k -> hidden) -> ELU -> dropout -> Linear(-> classes)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ExtrasHead(nn.Module):
    def __init__(self, base: nn.Module, cell_dim: int, extra_dim: int, n_classes: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.base, self.dropout = base, dropout
        # Head: cell_dim + extra_dim -> hidden -> n_classes
        self.lin1 = nn.Linear(cell_dim + extra_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_classes)

    def embed(self, data) -> torch.Tensor:
        h = self.base.embed(data)
        return torch.cat([h, data.extras.view(h.shape[0], -1)], 1)

    def forward(self, data) -> torch.Tensor:
        h = F.dropout(self.embed(data), p=self.dropout, training=self.training)
        h = F.elu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
