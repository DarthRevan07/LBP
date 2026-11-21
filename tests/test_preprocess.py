"""Spec for preprocess.py. Expected values were checked against skan 0.13 / skimage 0.26 on these exact phantoms.

(Raw skan on the phantoms gives: straight -> one tip-tip branch of 5.0 um; Y -> three tip-junction
branches of 2.5-2.74 um; ring -> one isolated cycle of 13.2 um vs true 4*pi = 12.57 um,
because the voxel path overestimates arc length by ~5%. Keep that bias in mind for length features.)
"""

import numpy as np
import pytest

from conftest import make_graph
from mitonet import preprocess as pp
from mitonet import invariants as inv

VOX = 0.1


def _graph(mask):
    return pp.graph_from_mask(mask, VOX, min_tip_length_um=0.5, junction_radius_um=0.3)


def test_straight_tube(straight_tube):
    g = _graph(straight_tube)
    f = inv.scalar_features(g)
    assert (f["n_tips"], f["n_junctions"], f["beta0"], f["beta1"]) == (2, 0, 1, 0)
    assert 4.5 < f["total_length_um"] < 5.5


def test_y_junction(y_tube):
    g = _graph(y_tube)
    f = inv.scalar_features(g)
    assert (f["n_tips"], f["n_junctions"], f["beta0"], f["beta1"]) == (3, 1, 1, 0)


def test_ring_is_one_loop(ring_tube):
    g = _graph(ring_tube)
    f = inv.scalar_features(g)
    assert (f["n_tips"], f["beta0"], f["beta1"]) == (0, 1, 1)
    assert abs(f["total_length_um"] - 4 * np.pi) / (4 * np.pi) < 0.10


def test_hollow_shell_does_not_create_cycles(straight_tube):
    # TOMM20 labels the outer membrane: emulate a hollow tube. After hole filling it must be the same graph.
    from scipy import ndimage as ndi
    hollow = straight_tube & ~ndi.binary_erosion(straight_tube, iterations=1)
    f = inv.scalar_features(_graph(hollow))
    assert f["beta1"] == 0


def test_simplify_preserves_invariants():
    # path 0-1-2-3 plus a triangle 3-4-5-3 hanging off node 3; nodes 1,2,4,5 have degree 2
    g = make_graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 3)], lengths=[1, 2, 3, 1, 1, 1])
    s = pp.simplify_graph(g)
    assert np.isclose(s.edge_length.sum(), g.edge_length.sum())
    assert inv.betti_numbers(s) == inv.betti_numbers(g) == (1, 1)
    deg = np.bincount(s.edges.ravel(), minlength=s.n_nodes)
    assert set(deg.tolist()) <= {1, 3}  # node 3 becomes degree 3 (tail + self-loop counts 2)


def test_simplify_isolated_loop_keeps_anchor():
    g = make_graph([(0, 1), (1, 2), (2, 0)], lengths=[1, 1, 1])
    s = pp.simplify_graph(g)
    assert s.n_nodes == 1 and s.n_edges == 1 and np.isclose(s.edge_length.sum(), 3)
    assert inv.betti_numbers(s) == (1, 1)


def test_prune_spurs_keeps_short_fragments():
    # junction 0 with two long arms and one 0.2 um spur; plus a separate 0.3 um fragment 4-5
    g = make_graph([(0, 1), (0, 2), (0, 3), (4, 5)], lengths=[3, 3, 0.2, 0.3])
    p = pp.simplify_graph(pp.prune_spurs(g, min_tip_length_um=0.5))
    f = inv.scalar_features(p)
    assert f["beta0"] == 2  # the small fragment is biology, not a spur
    assert f["n_junctions"] == 0 and f["n_tips"] == 4
