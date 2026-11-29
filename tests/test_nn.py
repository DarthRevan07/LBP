import pytest
import torch
from torch_geometric.data import Batch, Data

from mitonet.nn import MODELS, build_model
from mitonet.nn.dgcnn import sort_pool_k
from mitonet.nn.edge_aware import pna_degree_histogram
from mitonet.nn.readout import piece_index


def rand_graph(n, n_pieces, seed):
    g = torch.Generator().manual_seed(seed)
    comp = torch.arange(n) % n_pieces
    src, dst = [], []
    for c in range(n_pieces):  # a path per piece, plus an isolated node is allowed when a piece has 1 node
        idx = (comp == c).nonzero().ravel()
        src += idx[:-1].tolist()
        dst += idx[1:].tolist()
    ei = torch.tensor([src + dst, dst + src], dtype=torch.long).reshape(2, -1)
    return Data(x=torch.randn(n, 7, generator=g), edge_index=ei, edge_attr=torch.rand(ei.size(1), 4, generator=g),
                pos=torch.randn(n, 3, generator=g), comp=comp, y=torch.tensor([seed % 3]))


GRAPHS = [rand_graph(n, p, i) for i, (n, p) in enumerate([(30, 4), (12, 12), (50, 1), (25, 6)])]


def test_piece_index_unique_across_batch():
    b = Batch.from_data_list(GRAPHS)
    pid, _ = piece_index(b)
    assert int(pid.max()) + 1 == 4 + 12 + 1 + 6


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_backward(name):
    kw = {"in_dim": 7, "n_classes": 3}
    if name == "pna":
        kw["deg"] = pna_degree_histogram(GRAPHS)
    if name == "dgcnn":
        kw["k"] = sort_pool_k(GRAPHS)
    if name == "dgcnn_pc":
        kw = {"n_classes": 3, "in_feats": 7, "k": 5}
    m = build_model(name, **kw)
    b = Batch.from_data_list(GRAPHS)
    out = m(b)
    assert out.shape == (4, 3)
    torch.nn.functional.cross_entropy(out, b.y).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    assert m.embed(b).shape[0] == 4
    # a graph's output must not depend on the other graphs in its batch
    m.eval()
    single = m(Batch.from_data_list(GRAPHS[:1]))
    assert torch.allclose(single, m(b)[:1], atol=1e-5)


def test_readout_options():
    b = Batch.from_data_list(GRAPHS)
    for pool in ["attention", "mean", "max", "sum"]:
        for pieces in [True, False]:
            assert build_model("gine", in_dim=7, n_classes=3, cell_pool=pool, pieces=pieces)(b).shape == (4, 3)


def test_point_cloud_helpers():
    import numpy as np

    from mitonet.nn.dgcnn_pointcloud import normalize_cloud, random_rotate_z, sample_mask_points

    m = np.zeros((10, 20, 40), bool)
    m[4:6, 8:12, 5:35] = True
    p = sample_mask_points(m, 0.1, 500)
    assert p.shape == (500, 3) and p[:, 2].max() <= 3.55
    q = normalize_cloud(p)
    assert np.allclose(q.mean(0), 0, atol=1e-5) and q[:, 1].std() > q[:, 2].std()  # long axis -> first lateral column
    t = torch.as_tensor(q)
    r = random_rotate_z(t, torch.Generator().manual_seed(1))
    assert torch.allclose(r[:, 0], t[:, 0]) and torch.allclose(r[:, 1:].norm(dim=1), t[:, 1:].norm(dim=1), atol=1e-5)


def test_embed_then_gnn_and_rotation():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_gnn import rotate_about_z

    from mitonet.nn import GAT, GCN, EmbedThenGNN, NodeEmbedder

    gs = []
    for g in GRAPHS:
        g = g.clone()
        g.coords = torch.randn(g.num_nodes, 3)
        gs.append(g)
    b = Batch.from_data_list(gs)
    for gnn in [GCN(32, 3, hidden=32, layers=2), GAT(32, 3, hidden=32, layers=4, heads=4)]:
        for feat_dim, coords in [(7, True), (0, True), (7, False)]:
            bb = b.clone()
            if feat_dim == 0:
                bb.x = torch.zeros(bb.num_nodes, 0)
            m = EmbedThenGNN(NodeEmbedder(feat_dim, 32, use_coords=coords), gnn)
            assert m(bb).shape == (4, 3) and m.embed(bb).shape[0] == 4
    r = rotate_about_z(b)
    assert torch.allclose(r.coords[:, 0], b.coords[:, 0])
    assert torch.allclose(r.coords[:, 1:].norm(dim=1), b.coords[:, 1:].norm(dim=1), atol=1e-5)
