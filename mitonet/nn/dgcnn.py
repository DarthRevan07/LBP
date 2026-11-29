"""DGCNN for graph classification (Zhang, Cui, Neumann & Chen, AAAI 2018).

Stacked graph convolutions (tanh), concatenated channels, SortPooling keeps the k nodes ranked by the
last channel, then 1-D convolutions read the sorted sequence. SortPooling is its own readout (no
PieceReadout). Choose k as e.g. the 60th percentile of training graph sizes: sort_pool_k(dataset).

For the point-cloud DGCNN (Wang et al. 2019) see dgcnn_pointcloud.py.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, SortAggregation


def sort_pool_k(dataset, q: float = 0.6, minimum: int = 10) -> int:
    return max(int(np.quantile([d.num_nodes for d in dataset], q)), minimum)


class DGCNN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, k: int, dropout: float = 0.5):
        super().__init__()
        assert k >= 10, "k too small for the 1-D convolutions (need k >= 10)"
        self.dropout = dropout

        # Graph conv layers: in_dim -> 32 -> 32 -> 32 -> 1 (the last channel is the sort key)
        self.conv1 = GCNConv(in_dim, 32)
        self.conv2 = GCNConv(32, 32)
        self.conv3 = GCNConv(32, 32)
        self.conv4 = GCNConv(32, 1)

        # SortPooling: keep k nodes, each with 32 + 32 + 32 + 1 = 97 channels -> [B, k * 97]
        self.sort_pool = SortAggregation(k)

        # 1-D conv 1: one 97-wide kernel per node (stride 97) -> 16 channels x k
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=97, stride=97)
        self.maxpool = nn.MaxPool1d(2, 2)

        # 1-D conv 2: 16 -> 32 channels, kernel 5 over the pooled node sequence
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=5, stride=1)
        self.out_dim = 32 * ((k - 2) // 2 + 1 - 4)

        # Classifier: flattened sequence -> 128 -> n_classes
        self.lin1 = nn.Linear(self.out_dim, 128)
        self.lin2 = nn.Linear(128, n_classes)

    def embed(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Graph conv layers (tanh, as in the paper)
        x1 = torch.tanh(self.conv1(x, edge_index))
        x2 = torch.tanh(self.conv2(x1, edge_index))
        x3 = torch.tanh(self.conv3(x2, edge_index))
        x4 = torch.tanh(self.conv4(x3, edge_index))

        # Concatenate all layers and sort-pool
        x = torch.cat([x1, x2, x3, x4], dim=-1)
        x = self.sort_pool(x, batch)

        # 1-D convolutions over the sorted node sequence
        x = F.relu(self.conv1d_1(x.unsqueeze(1)))
        x = self.maxpool(x)
        x = F.relu(self.conv1d_2(x))
        return x.flatten(1)

    def forward(self, data) -> torch.Tensor:
        h = self.embed(data)

        # Classifier (no activation on the final logits)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)
