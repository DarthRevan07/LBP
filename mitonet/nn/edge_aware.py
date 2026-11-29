"""Edge-aware message passing: GINE (Hu et al. 2020) and PNA (Corso et al. 2020).

PNA needs the in-degree histogram of the training graphs: pna_degree_histogram(train_dataset).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINEConv, PNAConv
from torch_geometric.utils import degree

from .readout import PieceReadout


class GINE(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, edge_dim: int = 4, dropout: float = 0.2,
                 cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        self.dropout = dropout

        # Layer 1: Input dim = in_dim -> MLP(in_dim -> 64 -> 64) = 64 output dim
        self.conv1 = GINEConv(nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64)),
                              train_eps=True, edge_dim=edge_dim)

        # Layer 2: Input dim = 64 -> MLP(64 -> 128 -> 128) = 128 output dim
        self.conv2 = GINEConv(nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128)),
                              train_eps=True, edge_dim=edge_dim)

        # Layer 3: Input dim = 128 -> MLP(128 -> 128 -> 128) = 128 output dim
        self.conv3 = GINEConv(nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128)),
                              train_eps=True, edge_dim=edge_dim)

        # Layer 4: Input dim = 128 -> MLP(128 -> 128 -> 128) = 128 output dim
        self.conv4 = GINEConv(nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128)),
                              train_eps=True, edge_dim=edge_dim)

        # Batch norm after each layer
        self.bn1, self.bn2 = nn.BatchNorm1d(64), nn.BatchNorm1d(128)
        self.bn3, self.bn4 = nn.BatchNorm1d(128), nn.BatchNorm1d(128)

        # Readout: nodes -> pieces -> cell (128-dim cell embedding)
        self.readout = PieceReadout(128, cell_pool, pieces)

        # Classifier: cell embedding -> 64 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, 64)
        self.lin2 = nn.Linear(64, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Layer 1
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(self.bn1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(self.bn2(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3 (residual)
        x = x + F.relu(self.bn3(self.conv3(x, edge_index, edge_attr)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 4 (residual)
        x = x + F.relu(self.bn4(self.conv4(x, edge_index, edge_attr)))

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


def pna_degree_histogram(dataset) -> torch.Tensor:
    hist = torch.zeros(1, dtype=torch.long)
    for d in dataset:
        deg = degree(d.edge_index[1], d.num_nodes, dtype=torch.long)
        b = torch.bincount(deg)
        if b.numel() > hist.numel():
            hist = torch.cat([hist, hist.new_zeros(b.numel() - hist.numel())])
        hist[: b.numel()] += b
    return hist


class PNA(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, deg: torch.Tensor, edge_dim: int = 4, dropout: float = 0.2,
                 cell_pool: str = "attention", pieces: bool = True):
        super().__init__()
        self.dropout = dropout
        aggregators = ["mean", "min", "max", "std"]
        scalers = ["identity", "amplification", "attenuation"]

        # Layer 1: Input dim = in_dim -> 64 output dim
        self.conv1 = PNAConv(in_dim, 64, aggregators, scalers, deg, edge_dim=edge_dim)

        # Layer 2: Input dim = 64 -> 128 output dim (4 towers of 32)
        self.conv2 = PNAConv(64, 128, aggregators, scalers, deg, edge_dim=edge_dim, towers=4, divide_input=False)

        # Layer 3: Input dim = 128 -> 128 output dim (4 towers of 32)
        self.conv3 = PNAConv(128, 128, aggregators, scalers, deg, edge_dim=edge_dim, towers=4, divide_input=False)

        # Batch norm after each layer
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(128)

        # Readout: nodes -> pieces -> cell (128-dim cell embedding)
        self.readout = PieceReadout(128, cell_pool, pieces)

        # Classifier: cell embedding -> 64 -> n_classes
        self.lin1 = nn.Linear(self.readout.out_dim, 64)
        self.lin2 = nn.Linear(64, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Layer 1
        x = F.relu(self.bn1(self.conv1(x, edge_index, edge_attr)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2
        x = F.relu(self.bn2(self.conv2(x, edge_index, edge_attr)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3 (residual)
        x = x + F.relu(self.bn3(self.conv3(x, edge_index, edge_attr)))

        # Pool node embeddings into one vector per cell
        return self.readout(x, data)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
