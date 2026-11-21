import numpy as np

from conftest import make_graph
from mitonet import invariants as inv


def _cycle(n):
    return make_graph([(i, (i + 1) % n) for i in range(n)])


def test_cycle_normalized_spectrum():
    n = 7
    ev = inv.laplacian_spectrum(_cycle(n), normalized=True)
    expected = np.sort(1 - np.cos(2 * np.pi * np.arange(n) / n))
    assert np.allclose(ev, expected, atol=1e-10)


def test_zero_multiplicity_equals_components():
    g = make_graph([(0, 1), (2, 3), (3, 4)])
    ev = inv.laplacian_spectrum(g)
    assert np.sum(np.abs(ev) < 1e-9) == inv.betti_numbers(g)[0] == 2


def test_self_loop_and_parallel_edges_count_in_beta1():
    g = make_graph([(0, 0), (0, 1), (0, 1)])  # a self-loop plus a 2-cycle
    assert inv.betti_numbers(g) == (1, 2)


def test_heat_trace_limits():
    g = make_graph([(0, 1), (1, 2), (3, 4)])
    ev = inv.laplacian_spectrum(g)
    h = inv.heat_trace_signature(ev, np.array([0.0, 1e6]), normalization=None)
    assert np.isclose(h[0], g.n_nodes) and np.isclose(h[1], 2)


def test_permutation_invariance():
    rng = np.random.default_rng(0)
    g = make_graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (3, 5)], lengths=rng.uniform(0.5, 3, 6))
    perm = rng.permutation(g.n_nodes)
    inv_perm = np.argsort(perm)
    h = make_graph(inv_perm[g.edges], lengths=g.edge_length, n_nodes=g.n_nodes)
    v1, names = inv.feature_vector(g)
    v2, _ = inv.feature_vector(h)
    assert np.allclose(v1, v2)
    assert "beta1" in names
