import numpy as np
import pandas as pd
import pytest

from mitonet.node_feats import FEATURE_SETS, build_node_features, edge_features, select
from mitonet.node_feats.context import cell_frame, context


def toy():
    """Path 0-1-2-3 (unit lengths) + triangle 4-5-6 + isolated node 7 + self-loop on 8."""
    pos = np.array([[0, 0, i] for i in range(4)] + [[5, 0, 0], [5, 1, 0], [5, 0, 1], [9, 9, 9], [2, 8, 8]], float)
    e = pd.DataFrame({"u": [0, 1, 2, 4, 5, 6, 8], "v": [1, 2, 3, 5, 6, 4, 8],
                      "length_um": [1, 1, 1, 1, 1.5, 1, 3.0], "mean_width_um": [0.3] * 7,
                      "tortuosity": [1, 1, 1, 1, 1, 1, np.nan]})
    deg = np.bincount(e[["u", "v"]].to_numpy().ravel(), minlength=9)
    n = pd.DataFrame({"node_id": range(9), "comp_id": 0, "z": pos[:, 0], "y": pos[:, 1], "x": pos[:, 2],
                      "degree": deg, "width": 0.25})
    return n, e


def test_local_and_topology():
    n, e = toy()
    f = build_node_features(n, e, ["local", "topology"])
    assert len(f) == 9 and not f.isna().any().any()
    assert f["local__is_tip"].tolist() == [1, 0, 0, 1, 0, 0, 0, 0, 0]
    assert f.loc[7, "local__is_isolated"] == 1 and f.loc[8, "local__has_self_loop"] == 1
    # path interior nodes carry all betweenness; normalised: node 1 lies on 2 of 6 ordered pairs... = 4/6
    assert f.loc[1, "topology__betweenness"] == pytest.approx(4 / 6)
    assert f.loc[0, "topology__betweenness"] == 0
    assert f["topology__on_cycle"].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 1]
    assert f.loc[0, "topology__piece_cycles"] == 0 and f.loc[4, "topology__piece_cycles"] == 1
    assert f.loc[1, "topology__dist_to_tip"] == pytest.approx(np.log1p(1.0))


def test_rwse_density_and_select():
    n, e = toy()
    f = build_node_features(n, e, ["rwse", "density"])
    assert f.loc[0, "rwse__p1"] == 0 and f.loc[0, "rwse__p2"] == pytest.approx(0.5)  # 0->1->0 with prob 1/2
    assert f.loc[4, "rwse__p3"] == pytest.approx(0.25)  # triangle: 2 * (1/2)^3
    assert f.loc[8, "rwse__p1"] == pytest.approx(1.0)  # self-loop returns immediately
    assert f.loc[0, "density__nodes_1um"] == pytest.approx(np.log1p(1))
    assert list(select(f, ["rwse:p1"]).columns) == ["rwse__p1"]
    assert edge_features(e).shape == (7, 4)


def test_context_frame():
    shape = (20, 40, 60)
    mem = np.zeros(shape, bool)
    mem[2:18, 5:35, 5:55] = True
    dna = np.zeros(shape, bool)
    dna[6:14, 15:25, 25:35] = True
    fr = cell_frame({"dna": dna, "membrane": mem}, 1.0)
    nodes = pd.DataFrame({"z": [10.0, 10.0], "y": [20.0, 20.0], "x": [30.0, 52.0]})
    c = context(nodes, fr)
    assert c.loc[0, "d_nuc_um"] < 0 < c.loc[1, "d_nuc_um"]
    assert c.loc[0, "radial"] < 0.2 < 0.8 < c.loc[1, "radial"]
    assert c.loc[1, "axis1"] > 0.9 and c.loc[0, "axis1"] < 0.1  # long axis is x


def test_feature_sets_need_frame():
    n, e = toy()
    with pytest.raises(ValueError):
        build_node_features(n, e, FEATURE_SETS["morpho"])
