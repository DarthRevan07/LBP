"""Spec section 8: matching and cluster bootstrap."""

import numpy as np
import pandas as pd
import pytest

from mitonet import matching as mt


def _cells(n=1200, n_fov=60, seed=1, effect=1.0):
    rng = np.random.default_rng(seed)
    V = rng.lognormal(14, 0.3, n)
    fov = rng.integers(0, n_fov, n)
    stage = np.where(rng.random(n) < 0.7, "M0", "M3")
    x = 40 * (V / V.mean()) ** 0.3 * rng.lognormal(0, 0.25, n)
    x = np.where(stage == "M3", x * effect, x)
    return pd.DataFrame({"cell_id": np.arange(n) + 1000, "stage": stage, "V": V, "fov": fov, "x": x})


def test_match_sets_respect_window_and_minimum():
    c = _cells()
    m = mt.build_match_sets(c, var="V", tol=0.05, min_matches=10, max_controls=30, seed=0)
    V = c.set_index("cell_id").V
    assert (np.abs(V[m.ctrl_id].to_numpy() - V[m.cell_id].to_numpy()) / V[m.cell_id].to_numpy() <= 0.05).all()
    assert m.groupby("cell_id").size().max() <= 30 and (m.n_window >= 10).all()
    assert set(c.set_index("cell_id").stage[m.ctrl_id]) == {"M0"}


def test_effect_recovered():
    c = _cells(effect=1.2)
    m = mt.build_match_sets(c, var="V", seed=0)
    th = mt.stage_effect(c.set_index("cell_id").x, m, summary="geomean")["M3"]
    assert th == pytest.approx(1.2, abs=0.05)


@pytest.mark.parametrize("summary", ["median", "geomean"])
def test_permuted_labels_give_null(summary):
    c = _cells(effect=1.0, seed=3)
    c["stage"] = np.random.default_rng(7).permutation(c.stage.to_numpy())
    m = mt.build_match_sets(c, var="V", seed=0)
    d = mt.MatchedDesign(c.cell_id.to_numpy(), m)
    cnt = mt.cluster_bootstrap(c.fov.to_numpy(), B=300, seed=0)
    lo, hi = mt.percentile_ci(d.theta(c.x.to_numpy(), cnt, summary)["M3"])
    assert lo <= 1.0 <= hi


def test_bootstrap_resamples_fovs_not_cells():
    fov = np.repeat([10, 20, 30, 40], [5, 1, 3, 7])
    cnt, drawn = mt.cluster_bootstrap(fov, B=200, seed=0, return_fovs=True)
    assert drawn.shape == (200, 4) and set(np.unique(drawn)) <= {10, 20, 30, 40}
    for b in range(200):
        present = set(fov[cnt[b] > 0])
        assert present <= set(drawn[b])  # cells only from sampled FOVs
        for f in set(drawn[b]):  # each sampled FOV contributes (multiplicity x size) cell draws
            assert cnt[b][fov == f].sum() == (drawn[b] == f).sum() * (fov == f).sum()
