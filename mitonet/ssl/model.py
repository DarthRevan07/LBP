"""Self-supervised cell-graph encoder (VICReg + optional masked-node reconstruction).

    view -> NodeEmbedder(12 descriptors + Fourier coords -> 64) -> [masked nodes := learned token]
         -> GINE x3 (edge features: log length, width, tortuosity, self-loop) -> PieceReadout -> h (128)
         -> projector 128 -> 512 -> 512 -> 512 = z (loss only)
    node embeddings of masked nodes -> decoder -> their 12 descriptors (reconstruction loss)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINEConv

from mitonet.nn.node_embed import NodeEmbedder
from mitonet.nn.readout import PieceReadout


class SSLEncoder(nn.Module):
    def __init__(self, feat_dim: int = 12, edge_dim: int = 4, emb_dim: int = 64, hidden: int = 128, dropout: float = 0.1,
                 cell_pool: str = "mean", pieces: bool = True, use_coords: bool = True, n_freq: int = 16, freq_scale: float = 2.0):
        super().__init__()
        self.dropout = dropout

        # Node input: 12 descriptors + 3 coords (Fourier, 2 * n_freq) -> 64
        self.embedder = NodeEmbedder(feat_dim, emb_dim, use_coords, n_freq, freq_scale, False, dropout)

        # Masked nodes: whole input replaced by this learned 64-dim token
        self.mask_token = nn.Parameter(torch.zeros(emb_dim))

        # Layer 1: 64 -> MLP(64 -> 128 -> 128) = 128
        self.conv1 = GINEConv(nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                              train_eps=True, edge_dim=edge_dim)

        # Layer 2: 128 -> MLP(128 -> 128 -> 128) = 128
        self.conv2 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                              train_eps=True, edge_dim=edge_dim)

        # Layer 3: 128 -> MLP(128 -> 128 -> 128) = 128
        self.conv3 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                              train_eps=True, edge_dim=edge_dim)

        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(hidden), nn.BatchNorm1d(hidden), nn.BatchNorm1d(hidden)

        # Readout: nodes -> pieces -> cell = 128
        self.readout = PieceReadout(hidden, cell_pool, pieces)
        self.out_dim = self.readout.out_dim

    def nodes(self, data) -> torch.Tensor:
        x = self.embedder(data)
        mask = getattr(data, "mask", None)
        if mask is not None and mask.any():
            x = torch.where(mask[:, None], self.mask_token.expand_as(x), x)
        ei, ea = data.edge_index, data.edge_attr

        # Layer 1
        x = F.elu(self.bn1(self.conv1(x, ei, ea)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2 (residual)
        x = x + F.elu(self.bn2(self.conv2(x, ei, ea)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3 (residual)
        x = x + F.elu(self.bn3(self.conv3(x, ei, ea)))
        return x

    def forward(self, data) -> tuple[torch.Tensor, torch.Tensor]:
        """(cell embedding h [B, 128], node embeddings [N, 128])"""
        hn = self.nodes(data)
        return self.readout(hn, data), hn

    def embed(self, data) -> torch.Tensor:
        return self.forward(data)[0]


class Projector(nn.Module):
    def __init__(self, in_dim: int = 128, dim: int = 512):
        super().__init__()
        # 128 -> 512 -> 512 -> 512 (VICReg expander; last layer linear)
        self.lin1, self.bn1 = nn.Linear(in_dim, dim), nn.BatchNorm1d(dim)
        self.lin2, self.bn2 = nn.Linear(dim, dim), nn.BatchNorm1d(dim)
        self.lin3 = nn.Linear(dim, dim)

    def forward(self, h):
        h = F.relu(self.bn1(self.lin1(h)))
        h = F.relu(self.bn2(self.lin2(h)))
        return self.lin3(h)


class Decoder(nn.Module):
    """Node embedding (128) -> 64 -> 12 descriptors, applied to masked nodes only."""

    def __init__(self, in_dim: int = 128, out_dim: int = 12):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(in_dim, 64), nn.Linear(64, out_dim)

    def forward(self, h):
        return self.lin2(F.elu(self.lin1(h)))


def vicreg(z1: torch.Tensor, z2: torch.Tensor, lam: float = 25.0, mu: float = 25.0, nu: float = 1.0, eps: float = 1e-4) -> dict:
    """Bardes et al. 2022. Invariance (MSE between views), variance hinge (std >= 1 per dimension), covariance
    (off-diagonal squared, / d)."""
    n, d = z1.shape
    inv = F.mse_loss(z1, z2)

    def var(z):
        return F.relu(1.0 - torch.sqrt(z.var(0) + eps)).mean()

    def cov(z):
        z = z - z.mean(0)
        c = (z.T @ z) / (n - 1)
        off = c - torch.diag(torch.diag(c))
        return off.pow(2).sum() / d

    v, c = var(z1) + var(z2), cov(z1) + cov(z2)
    return {"loss": lam * inv + mu * v + nu * c, "invariance": inv, "variance": v, "covariance": c}


def masked_reconstruction(pred: torch.Tensor, target: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """GraphMAE scaled cosine error on masked nodes: mean (1 - cos)^alpha."""
    if pred.numel() == 0:
        return pred.sum() * 0
    return (1 - F.cosine_similarity(pred, target, dim=-1)).pow(alpha).mean()


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    """RankMe (Garrido et al. 2023): exp(entropy of normalised singular values). 1 = collapsed, d = full."""
    s = torch.linalg.svdvals(h - h.mean(0))
    p = s / s.sum().clamp_min(1e-12) + 1e-12
    return float(torch.exp(-(p * p.log()).sum()))
