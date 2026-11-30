"""Cell-graph models. Every model: forward(data) -> logits, embed(data) -> cell embedding.

    from mitonet.nn import build_model
    model = build_model("gine", in_dim=33, n_classes=6)
"""

from .dgcnn import DGCNN
from .dgcnn_pointcloud import DGCNNPointCloud
from .edge_aware import GINE, PNA
from .gat import GAT
from .gcn import GCN
from .mlp import HeuristicMLP
from .node_embed import EmbedThenGNN, NodeEmbedder
from .readout import CellGraphClassifier, PieceReadout
from .scatter_gcn import ScatterGCN

MODELS = {"gcn": GCN, "gat": GAT, "gine": GINE, "pna": PNA, "dgcnn": DGCNN, "dgcnn_pc": DGCNNPointCloud, "scatter_gcn": ScatterGCN}


def build_model(name: str, **kwargs):
    return MODELS[name](**kwargs)


__all__ = ["MODELS", "build_model", "CellGraphClassifier", "PieceReadout", "GCN", "GAT", "GINE", "PNA", "DGCNN", "DGCNNPointCloud", "ScatterGCN", "HeuristicMLP",
           "NodeEmbedder", "EmbedThenGNN"]
