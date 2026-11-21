import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from conftest import make_graph
from mitonet import embed as em


def _encode(enc, g):
    enc.eval()
    with torch.no_grad():
        d = em.to_pyg(g)
        d.batch = torch.zeros(d.num_nodes, dtype=torch.long)
        return enc(d).numpy().ravel()


def test_to_pyg_keeps_parallel_edges():
    g = make_graph([(0, 1), (0, 1), (1, 2)], lengths=[1, 2, 3])
    d = em.to_pyg(g)
    assert d.edge_index.shape[1] == 2 * g.n_edges


def test_gine_is_1wl_blind_on_cubic_graphs(prism_and_k33):
    """Documented limitation: equal edge lengths -> prism and K_{3,3} collide."""
    torch.manual_seed(0)
    prism, k33 = prism_and_k33
    enc = em.build_gine_encoder(node_dim=em.to_pyg(prism).x.shape[1], edge_dim=em.to_pyg(prism).edge_attr.shape[1])
    assert np.allclose(_encode(enc, prism), _encode(enc, k33), atol=1e-5)


def test_edge_lengths_break_the_tie(prism_and_k33):
    torch.manual_seed(0)
    prism, k33 = prism_and_k33
    # Same global multiset of lengths (six 0.5, three 2.0), but in K33 all three long edges meet at node 0,
    # so the local (degree, length) neighbourhoods differ and weighted 1-WL separates the graphs.
    prism.edge_length = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0])
    k33.edge_length = np.array([2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    enc = em.build_gine_encoder(node_dim=em.to_pyg(prism).x.shape[1], edge_dim=em.to_pyg(prism).edge_attr.shape[1])
    assert not np.allclose(_encode(enc, prism), _encode(enc, k33), atol=1e-4)


def test_locally_regular_lengths_still_collide(prism_and_k33):
    """Lengths only help when they break LOCAL regularity: here every node in both graphs sees {0.5, 0.5, 2.0}."""
    torch.manual_seed(0)
    prism, k33 = prism_and_k33
    prism.edge_length = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0])
    k33.edge_length = np.array([0.5, 0.5, 2.0, 0.5, 2.0, 0.5, 2.0, 0.5, 0.5])  # a perfect matching gets 2.0
    enc = em.build_gine_encoder(node_dim=em.to_pyg(prism).x.shape[1], edge_dim=em.to_pyg(prism).edge_attr.shape[1])
    assert np.allclose(_encode(enc, prism), _encode(enc, k33), atol=1e-5)


def test_permutation_invariance():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    g = make_graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (3, 5)], lengths=rng.uniform(0.5, 3, 6))
    perm = rng.permutation(g.n_nodes)
    h = make_graph(np.argsort(perm)[g.edges], lengths=g.edge_length, n_nodes=g.n_nodes)
    d = em.to_pyg(g)
    for enc in (em.build_gine_encoder(d.x.shape[1], d.edge_attr.shape[1]), em.build_deepsets_encoder(d.edge_attr.shape[1])):
        assert np.allclose(_encode(enc, g), _encode(enc, h), atol=1e-5)
