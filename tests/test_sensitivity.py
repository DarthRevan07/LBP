"""Connectivity and resolution knobs in preprocess.py: synthetic specs + checks on real Allen TOMM20 cells.

Only properties that must hold are asserted. The sweep results themselves (component counts move by
tens of percent with either knob, and not monotonically with resolution) are not.
"""

from pathlib import Path

import numpy as np
import pytest

from mitonet import preprocess as pp

# --- synthetic -----------------------------------------------------------------------------------


def _two_voxels(offset):
    m = np.zeros((4, 4, 4), bool)
    m[1, 1, 1] = True
    m[tuple(np.add((1, 1, 1), offset))] = True
    return m


@pytest.mark.parametrize(
    "offset, expected",
    [
        ((0, 0, 1), {6: 1, 18: 1, 26: 1}),  # shared face
        ((0, 1, 1), {6: 2, 18: 1, 26: 1}),  # shared edge only
        ((1, 1, 1), {6: 2, 18: 2, 26: 1}),  # shared corner only
    ],
)
def test_connectivity_definitions(offset, expected):
    m = _two_voxels(offset)
    for c, n in expected.items():
        assert pp.label_components(m, c, fill_holes=False)[1] == n


def test_invalid_connectivity_raises():
    with pytest.raises(ValueError):
        pp.label_components(np.ones((3, 3, 3), bool), connectivity=8)


def test_hollow_cube_is_filled():
    solid = np.zeros((9, 9, 9), bool)
    solid[2:7, 2:7, 2:7] = True
    shell = solid.copy()
    shell[3:6, 3:6, 3:6] = False
    for c in (6, 18, 26):
        s = pp.component_stats(shell, 0.1, connectivity=c)
        assert s["n_components"] == 1
        assert np.isclose(s["total_volume_um3"], solid.sum() * 0.1**3)


def test_resample_native_is_identity():
    m = np.random.default_rng(0).random((10, 12, 14)) > 0.5
    out, vox = pp.resample_isotropic(m, (0.1, 0.1, 0.1))
    assert vox == 0.1 and out.dtype == bool and np.array_equal(out, m)


def test_resample_anisotropic_shape():
    m = np.zeros((10, 30, 30), bool)
    out, vox = pp.resample_isotropic(m, (0.3, 0.1, 0.1))
    assert vox == pytest.approx(0.1) and out.shape == (30, 30, 30)


@pytest.mark.parametrize("target", [0.05, 0.2, 0.3])
def test_resample_preserves_sphere(target):
    # a 1.5 um-radius ball sampled at 0.1 um: volume and single-component topology survive resampling
    z, y, x = np.indices((40, 40, 40)) * 0.1
    ball = (z - 2) ** 2 + (y - 2) ** 2 + (x - 2) ** 2 <= 1.5**2
    s0 = pp.component_stats(ball, 0.1)
    out, vox = pp.resample_isotropic(ball, 0.1, target)
    s1 = pp.component_stats(out, vox)
    assert s1["n_components"] == 1
    assert s1["total_volume_um3"] == pytest.approx(s0["total_volume_um3"], rel=0.05)


# --- real Allen TOMM20 crops ------------------------------------------------------------------------

DOWNLOADS = Path(__file__).resolve().parents[1] / "data/allen/downloads"
ALLEN_VOXEL_UM = 0.108333
STRUCT_CHANNEL = 3  # crop_seg channels: dna, membrane, membrane_roof, struct, struct_roof (manifest name_dict)
REAL_CELLS = {  # two per stage (one M6M7_single)
    231131: "M0", 231497: "M0",
    231028: "M1M2", 231862: "M1M2",
    231218: "M3", 254284: "M3",
    230741: "M4M5", 231008: "M4M5",
    230748: "M6M7_single",
}


def _load_mito(cell_id):
    tifffile = pytest.importorskip("tifffile")
    files = list(DOWNLOADS.glob(f"{cell_id}_*.ome.tif"))
    if not files:
        pytest.skip(f"cell {cell_id} not downloaded")
    stack = tifffile.imread(files[0])
    assert stack.ndim == 4 and stack.shape[1] == 5, "expected a ZCYX crop_seg with 5 channels"
    return stack[:, STRUCT_CHANNEL] > 0


@pytest.fixture(scope="module", params=list(REAL_CELLS), ids=lambda c: f"{REAL_CELLS[c]}-{c}")
def real_mask(request):
    return _load_mito(request.param)


@pytest.mark.parametrize("target", [None, 2 * ALLEN_VOXEL_UM], ids=["native", "2x-coarser"])
def test_real_connectivity_ordering_and_volume(real_mask, target):
    rows = pp.component_sensitivity(real_mask, ALLEN_VOXEL_UM, target_voxels_um=(target,))
    n = {r["connectivity"]: r["n_components"] for r in rows}
    assert n[6] >= n[18] >= n[26] >= 1
    vols = [r["total_volume_um3"] for r in rows]
    assert np.allclose(vols, vols[0])  # connectivity only regroups voxels


def test_real_components_nest(real_mask):
    lab6, _ = pp.label_components(real_mask, 6)
    lab26, _ = pp.label_components(real_mask, 26)
    fg = lab6 > 0
    assert np.array_equal(fg, lab26 > 0)
    pairs = np.unique(np.stack([lab6[fg], lab26[fg]]), axis=1)
    assert len(np.unique(pairs[0])) == pairs.shape[1]  # each 6-component sits in exactly one 26-component


def test_real_downsampling_keeps_most_volume(real_mask):
    # measured on these cells: 2x coarser keeps 90-98% of the volume (thin tubules fall below the 0.5 threshold)
    native = pp.component_stats(real_mask, ALLEN_VOXEL_UM)
    out, vox = pp.resample_isotropic(real_mask, ALLEN_VOXEL_UM, 2 * ALLEN_VOXEL_UM)
    coarse = pp.component_stats(out, vox)
    assert vox == pytest.approx(2 * ALLEN_VOXEL_UM)
    assert 0.85 <= coarse["total_volume_um3"] / native["total_volume_um3"] <= 1.0
