"""MLP with a classification head on per-cell heuristic features (approach i)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class HeuristicMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        # Layer 1: Input dim = in_dim -> hidden
        self.lin1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)

        # Layers 2..L: hidden -> hidden
        self.hidden_layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers - 1))
        self.hidden_norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers - 1))

        # Classification head: hidden -> n_classes
        self.head = nn.Linear(hidden, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        # Layer 1
        x = F.relu(self.bn1(self.lin1(x)))

        # Layers 2..L
        for lin, bn in zip(self.hidden_layers, self.hidden_norms):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(bn(lin(x)))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)

        # Classification head (no activation on the logits)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h)
