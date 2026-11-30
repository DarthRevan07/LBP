"""Spec section 8: degradation operator."""

import numpy as np
import pytest

from conftest import tube_volume
from mitonet import degrade as dg
from mitonet.preprocess import label_components

VOX = dg.VOXEL_UM
SHAPE = (40, 60, 60)


def _tubes(lines, radius_um=0.2):
    return tube_volume(lines, shape=SHAPE, voxel_um=VOX, radius_um=radius_um)


def test_grid_size_and_ids():
    g = dg.settings_grid()
    assert sum(s.in_R for s in g) == 240
    stress = [s for s in g if s.family == "stress"]
    assert len(stress) == 1 and stress[0].conn == 6
    assert dg.R0.setting_id == "k1_t0.5_s1_c26_m0_struct"
    assert dg.Setting(k=1.4).setting_id == "k1.4_t0.5_s1_c26_m0_struct"


def test_identity_at_r0():
    m = _tubes([[(2.0, 1.5, 1.0), (2.0, 1.5, 5.5)], [(2.2, 4.0, 1.0), (2.2, 4.0, 5.0)], [(1.5, 2.5, 3.0), (2.5, 5.5, 3.5)]])
    lab, vox = dg.degrade_mask(m, VOX, dg.R0)
    assert vox == VOX
    assert np.mean((lab > 0) != m) < 0.01
    assert lab.max() == label_components(m, 26)[1]


def _parallel_pair(gap_um, radius_um=0.2):
    # two cylinders along x, side by side in y, surface gap gap_um
    y0 = 3.0
    y1 = y0 + 2 * radius_um + gap_um
    return _tubes([[(2.0, y0, 1.0), (2.0, y0, 5.5)], [(2.0, y1, 1.0), (2.0, y1, 5.5)]], radius_um)


@pytest.mark.xfail(strict=True, reason=(
    "Spec 8 merge test is not satisfiable with the spec operator: the axial blur (native FWHM 0.80 um) "
    "drops isolated tubes of radius 0.2-0.4 um below tau before the 0.15 um lateral gap fills, so the pair "
    "is lost, not merged. Needs an owner decision (see report of 2026-11-28)."))
def test_close_cylinders_merge_by_k2():
    m = _parallel_pair(0.15)
    assert dg.degrade_mask(m, VOX, dg.Setting(k=1.0))[0].max() == 2
    assert dg.degrade_mask(m, VOX, dg.Setting(k=2.0))[0].max() == 1


@pytest.mark.parametrize("k", [1.4, 1.6, 2.0])
def test_thin_rod_is_lost(k):
    m = np.zeros(SHAPE, bool)
    m[20, 30, 10:50] = True
    assert dg.degrade_mask(m, VOX, dg.Setting(k=1.0))[0].max() == 1
    assert dg.degrade_mask(m, VOX, dg.Setting(k=k, tau=0.5))[0].max() == 0


def test_psf_volume():
    assert dg.psf_volume_um3(1.0) == pytest.approx(0.0445, abs=5e-4)
    assert dg.psf_volume_um3(2.0) == pytest.approx(8 * dg.psf_volume_um3(1.0))


def test_downsample_voxel_and_shape():
    m = _tubes([[(2.0, 3.0, 1.0), (2.0, 3.0, 5.5)]])[:39, :59]  # odd shapes get cropped
    lab, vox = dg.degrade_mask(m, VOX, dg.Setting(s=2))
    assert vox == pytest.approx(2 * VOX) and lab.shape == (19, 29, 30) and lab.max() == 1


def test_min_psf_drops_small_and_relabels():
    m = _tubes([[(2.0, 3.0, 1.0), (2.0, 3.0, 5.5)]])
    m[5, 5, 5] = m[35, 55, 55] = True  # two 1-voxel specks
    assert dg.degrade_mask(m, VOX, dg.Setting(min_psf=0))[0].max() == 3
    lab = dg.degrade_mask(m, VOX, dg.Setting(min_psf=1))[0]
    assert lab.max() == 1 and set(np.unique(lab)) == {0, 1}


@pytest.mark.parametrize("k", [1.4, 2.0])
def test_volume_preserving_keeps_volume_and_thin_tubes(k):
    m = _tubes([[(2.0, 3.0, 1.0), (2.0, 3.0, 5.5)]], radius_um=0.2)
    st = dg.Setting(k=k, tau_mode="vol", in_R=False)
    lab, vox = dg.degrade_mask(m, VOX, st)
    assert lab.max() == 1  # the fixed-tau operator loses this tube at k >= 1.4
    # a straight tube has heavily tied field values, so check volume on an asymmetric phantom
    a = _tubes([[(2.0, 1.5, 1.0), (2.4, 2.1, 5.5)], [(1.5, 2.5, 3.0), (2.5, 5.5, 3.7)]], radius_um=0.25)
    la, _ = dg.degrade_mask(a, VOX, st)
    assert (la > 0).sum() == pytest.approx(a.sum(), rel=0.01)
    assert st.family == "volpres" and st.setting_id.startswith(f"k{k:g}_tV_")


def test_families():
    fam = [s.family for s in dg.settings_grid()]
    assert fam.count("R") == 240 and fam.count("stress") == 1 and fam.count("volpres") == 80
