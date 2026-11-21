import numpy as np
import pytest

from conftest import make_graph
from mitonet import topology as top
from mitonet import invariants as inv
from mitonet.simulate import FFState


def test_library_toy_zigzag():
    """Pins the dionysus semantics the implementation relies on (passes without your code)."""
    d = pytest.importorskip("dionysus")
    f = d.Filtration([d.Simplex([0]), d.Simplex([1]), d.Simplex([0, 1])])
    _, dgms, _ = d.zigzag_homology_persistence(f, [[0.0], [0.0], [1.0, 2.0]])
    assert sorted((p.birth, p.death) for p in dgms[0]) == [(0.0, 1.0), (0.0, np.inf), (2.0, np.inf)]


def test_library_cycle_extended_persistence():
    gudhi = pytest.importorskip("gudhi")
    n, st = 8, gudhi.SimplexTree()
    h = lambda i: min(i, n - i)
    for i in range(n):
        st.insert([i], filtration=h(i))
    for i in range(n):
        st.insert([i, (i + 1) % n], filtration=max(h(i), h((i + 1) % n)))
    st.extend_filtration()
    ordi, rel, ext_p, ext_m = st.extended_persistence()
    assert ordi == [] and rel == [] and ext_p == [(0, (0.0, 4.0))] and ext_m == [(1, (4.0, 0.0))]


def test_subdivide_preserves_homology():
    g = make_graph([(0, 0), (0, 1), (0, 1), (1, 2)])
    n, e = top.subdivide(g)
    h = make_graph(e, n_nodes=n)
    assert inv.betti_numbers(h) == inv.betti_numbers(g) == (1, 2)
    assert len({tuple(sorted(x)) for x in e}) == len(e)  # simple graph


def test_graph_extended_persistence_counts_loops():
    g = make_graph([(0, 1), (1, 2), (2, 0), (2, 3)])  # triangle with a tail
    f = top.node_function(g, kind="hks", t=1.0)
    ordi, rel, ext_p, ext_m = top.extended_persistence(g, f)
    assert sum(1 for dim, _ in ext_m if dim == 1) == 1  # one loop
    assert sum(1 for dim, _ in ext_p if dim == 0) == 1  # one component


def _state(groups, t):
    """groups: list of tuples of segment-end ids sharing a node."""
    n_ends = sum(len(g) for g in groups)
    node = np.empty(n_ends, int)
    for k, grp in enumerate(groups):
        node[list(grp)] = k
    return FFState(node_of_end=node, t=t)


def test_zigzag_fusion_then_fission():
    pytest.importorskip("dionysus")
    # two segments (ends 0,1 and 2,3); end 1 fuses with end 2 at t=1, splits at t=2
    traj = [_state([(0,), (1,), (2,), (3,)], 0), _state([(0,), (1, 2), (3,)], 1), _state([(0,), (1,), (2,), (3,)], 2)]
    bars = top.zigzag_from_ff_trajectory(traj)
    h0 = sorted(bars[0])
    assert h0 == [(0.0, 1.0), (0.0, np.inf), (2.0, np.inf)]


def test_zigzag_single_segment_loop():
    """The case that needs 3 pieces per segment: one segment closing on itself."""
    pytest.importorskip("dionysus")
    traj = [_state([(0,), (1,)], 0), _state([(0, 1)], 1), _state([(0, 1)], 2)]
    bars = top.zigzag_from_ff_trajectory(traj)
    assert sorted(bars[1]) == [(1.0, np.inf)]
    assert sorted(bars[0]) == [(0.0, np.inf)]
