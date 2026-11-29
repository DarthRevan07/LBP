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


# ---- resolution-sweep graph checks (docs/SPEC_resolution_sweep.md, section 8) ----

from conftest import tube_volume  # noqa: E402
from mitonet import components as cp  # noqa: E402
from mitonet import degrade as dg  # noqa: E402


def _network(seed, n_tubes=12, shape=(30, 70, 70)):
    rng = np.random.default_rng(seed)
    ext = np.array(shape) * VOX
    lines = [[tuple(rng.uniform(0.3, ext - 0.3)), tuple(rng.uniform(0.3, ext - 0.3))] for _ in range(n_tubes)]
    m = tube_volume(lines, shape=shape, voxel_um=VOX, radius_um=0.2)
    m[2, 2, 2] = m[27, 67, 2] = True  # isolated specks (single-voxel components)
    return m


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_graph_components_equal_mask_components(seed):
    m = _network(seed)
    labels, n = pp.label_components(m, 26)
    g = pp.graph_from_mask(m, VOX, labels=labels)
    assert inv.betti_numbers(g)[0] == n
    assert set(g.meta["node_comp"].tolist()) == set(range(1, n + 1))  # every component has a node, none on background


def test_torus_cycle_rank_equals_genus():
    zz, yy, xx = np.indices((30, 80, 80)) * VOX
    R, r = 2.5, 0.35
    m = (np.sqrt((np.hypot(yy - 4.0, xx - 4.0) - R) ** 2 + (zz - 1.6) ** 2) <= r)
    assert cp.mesh_genus(m, VOX)["genus"] == 1
    assert inv.betti_numbers(pp.graph_from_mask(m, VOX)) == (1, 1)


def test_merge_drops_short_blob_cycles_keeps_long_loops():
    # junction blob: triangle 0-1-2 of 0.1 um edges, each corner with a 3 um arm; plus a 4 um loop on node 0
    g = make_graph([(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (0, 0)], lengths=[0.1, 0.1, 0.1, 3, 3, 3, 4])
    m = pp.merge_close_junctions(g, radius_um=0.3)
    assert m.n_nodes == 4 and inv.betti_numbers(m) == (1, 1)  # triangle gone, the long self-loop kept


def test_prune_records_count_and_respects_radius():
    g = make_graph([(0, 1), (0, 2), (0, 3)], lengths=[3, 3, 0.6])
    g.meta["node_width"] = np.array([1.4, 0.4, 0.4, 0.4])  # junction radius 0.7 um > 0.6 um spur
    p = pp.prune_spurs(g, min_tip_length_um=0.5)
    assert p.meta["n_pruned"] == 1 and p.n_edges == 1


@pytest.mark.slow
def test_real_cell_largest_component_cycle_rank_vs_genus(capsys):
    import glob

    from mitonet.io import load_allen_crop_seg

    paths = glob.glob("data/allen/downloads/231131_*.ome.tif")
    if not paths:
        pytest.skip("cell 231131 not downloaded")
    m, _ = load_allen_crop_seg(paths[0])
    labels, n = pp.label_components(m, 26)
    big = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    from scipy import ndimage as ndi

    genus = cp.mesh_genus(big, dg.VOXEL_UM)["genus"]
    b1 = inv.betti_numbers(pp.graph_from_mask(big, dg.VOXEL_UM))[1]
    filled = ndi.binary_fill_holes(big)
    raw = inv.betti_numbers(pp.skeleton_to_graph(pp.skeletonize_mask(filled, False), dg.VOXEL_UM))[1]
    with capsys.disabled():
        print(f"\n231131 largest component: graph cycle rank {b1} (raw skeleton {raw}), mesh genus {genus:g}, "
              f"difference {b1 - genus:+g}")
    # Spec: report the difference. On 2026-11-28: 29 vs 39. The whole gap is already in the raw skeleton
    # (thinning closes handles whose tunnels are ~1-2 voxels), so assert only that post-processing loses no cycles.
    assert genus == 39 and b1 == raw


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(4))
def test_phantom_merges_and_losses_monotone_in_k(seed):
    # mitonet/simulate.py is still a stub, so the phantoms are random tube networks
    m = _network(seed, n_tubes=25)
    native, _ = dg.degrade_mask(m, VOX, dg.R0)
    frac = []
    for k in [1.0, 1.4, 2.0]:
        lab, _ = dg.degrade_mask(m, VOX, dg.Setting(k=k, tau_mode="vol", in_R=False))
        lin = cp.lineage_table(native, lab).lineage.value_counts()
        frac.append(lin.get("merged", 0) + lin.get("lost", 0))
    assert frac[0] == 0 and frac[0] <= frac[1] <= frac[2]
