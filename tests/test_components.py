"""Spec section 8: component tables and lineage."""

import numpy as np
import pytest

from mitonet import components as cp

VOX = 0.5  # 0.125 um^3 per voxel


def _labels():
    lab = np.zeros((10, 10, 10), np.int32)
    lab[0:2, 0:2, 0:2] = 1  # 8 vox
    lab[5:9, 5:6, 5:6] = 2  # 4 vox
    lab[9, 0, 0] = 3  # 1 vox
    return lab


def test_cell_summary_exact():
    t = cp.component_table(_labels(), VOX, psf_vol_um3=0.2)
    v = np.array([8, 4, 1]) * VOX ** 3
    s = cp.cell_summary(t)
    assert s["n_comp"] == 3 and s["n_comp_above_psf"] == 2  # 1 vox = 0.125 < 0.2
    assert s["V_mito_um3"] == pytest.approx(v.sum())
    assert s["largest_share"] == pytest.approx(8 / 13)
    assert s["vw_mean_vol_um3"] == pytest.approx((v ** 2).sum() / v.sum())
    assert s["N_eff"] == pytest.approx(13 ** 2 / 81)


def test_component_geometry():
    dna = np.zeros((10, 10, 10), bool)
    dna[0:2, 0:2, 0:2] = True
    t = cp.component_table(_labels(), VOX, 0.2, dna_mask=dna).set_index("comp_id")
    assert t.loc[1, "centroid_z_um"] == pytest.approx(0.25)
    assert (t.loc[2, ["extent_z_um", "extent_y_um", "extent_x_um"]].to_numpy() == [2.0, 0.5, 0.5]).all()
    assert t.loc[1, "d_nucleus_um"] == 0
    assert t.loc[3, "d_nucleus_um"] == pytest.approx(8 * VOX)  # (9,0,0) to (1,0,0)


def test_lineage_merge_split_loss():
    nat = np.zeros((4, 20, 20), np.int32)
    nat[1, 1:3, 1:5] = 1; nat[1, 1:3, 6:10] = 2  # 1 and 2 merge
    nat[1, 10:12, 1:15] = 3  # 3 splits
    nat[1, 16, 16] = 4  # 4 is lost
    nat[1, 16:18, 1:4] = 5  # 5 kept
    new = np.zeros_like(nat)
    new[1, 1:3, 1:10] = 1
    new[1, 10:12, 1:6] = 2; new[1, 10:12, 9:15] = 3
    new[1, 16:18, 1:4] = 4
    lin = cp.lineage_table(nat, new).set_index("native_comp_id")["lineage"]
    assert lin.to_dict() == {1: "merged", 2: "merged", 3: "split", 4: "lost", 5: "kept"}


def test_lineage_upsamples_coarse_labels():
    nat = np.zeros((4, 8, 8), np.int32)
    nat[0:2, 0:2, 0:4] = 1
    coarse = np.zeros((2, 4, 4), np.int32)
    coarse[0, 0, 0:2] = 7
    t = cp.lineage_table(nat, coarse, s=2)
    assert t.loc[0, "lineage"] == "kept" and t.loc[0, "target_comp_id"] == 7 and t.loc[0, "overlap_frac"] == 1
