"""Resolution degradation of binary masks for the resolution sweep (docs/SPEC_resolution_sweep.md, sections 3-4).

A setting r = (k, tau, s, conn, min_psf, channel) maps a native mask to a coarser label image:
fill cavities -> Gaussian blur to k x the native PSF -> block-mean resample by s -> threshold at tau
-> label with `conn` -> drop components below `min_psf` PSF volumes.

The expensive part (blur + resample) depends only on (k, s) and the mask, so it is split out as
`blur_resample`; `finish` reruns the cheap steps for any (tau, conn, min_psf).

This tests the robustness of measurements to coarsening, not the truth at finer scales: blurring a
binary mask is not re-imaging, and nothing finer than native can be simulated.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import relabel_sequential
from skimage.transform import downscale_local_mean

from .preprocess import label_components

VOXEL_UM = 0.108333
FWHM_NATIVE_UM = (0.80, 0.25, 0.25)  # (z, y, x): axial, lateral, lateral
FWHM_TO_SIGMA = 2.3548  # 2 sqrt(2 ln 2)
PSF_VOXELS_K1 = 35  # voxel count of one native PSF volume (0.0445 um^3 at 0.108333 um voxels)


@dataclass(frozen=True)
class Setting:
    k: float = 1.0  # PSF FWHM multiplier (per axis)
    tau: float = 0.5  # threshold on the blurred [0, 1] field
    s: int = 1  # integer block-mean downsampling factor
    conn: int = 26  # 6 (stress only), 18 or 26
    min_psf: float = 0.0  # drop components smaller than this many PSF volumes
    channel: str = "struct"
    in_R: bool = True  # member of the plausible set R
    tau_mode: str = "fixed"  # "fixed": threshold at tau; "vol": per-cell tau keeping the native mask volume

    @property
    def family(self) -> str:
        return "R" if self.in_R else ("volpres" if self.tau_mode == "vol" else "stress")

    @property
    def setting_id(self) -> str:
        t = "V" if self.tau_mode == "vol" else f"{self.tau:g}"
        return f"k{self.k:g}_t{t}_s{self.s}_c{self.conn}_m{self.min_psf:g}_{self.channel}"

    @property
    def cache_key(self) -> tuple:
        """What `blur_resample` depends on."""
        return (self.k, self.s, self.channel)


R0 = Setting()

DEFAULT_LEVELS = {
    "k": [1.0, 1.2, 1.4, 1.6, 2.0],
    "tau": [0.4, 0.5, 0.6],
    "s": [1, 2],
    "conn": [18, 26],
    "min_psf": [0, 1],
    "channel": ["struct", "struct_roof"],
}


def settings_grid(levels: dict | None = None, stress: bool = True, volpres: bool = True) -> list[Setting]:
    """All settings of the plausible set R (full factorial over `levels`), then the extra families.

    stress: r0 with conn = 6. volpres: every (k, s, conn, min_psf, channel) with tau chosen per cell so the
    thresholded volume equals the native filled-mask volume (80 settings by default). Both have in_R = False,
    and are analysed as their own families. The default grid has 240 settings in R.
    """
    lv = {**DEFAULT_LEVELS, **(levels or {})}
    names = ["k", "tau", "s", "conn", "min_psf", "channel"]
    grid = [Setting(float(k), float(t), int(s), int(c), float(m), str(ch))
            for k, t, s, c, m, ch in itertools.product(*(lv[n] for n in names))]
    if stress:
        grid.append(replace(R0, conn=6, in_R=False))
    if volpres:
        grid += [Setting(float(k), 0.5, int(s), int(c), float(m), str(ch), in_R=False, tau_mode="vol")
                 for k, s, c, m, ch in itertools.product(*(lv[n] for n in ["k", "s", "conn", "min_psf", "channel"]))]
    ids = [g.setting_id for g in grid]
    assert len(set(ids)) == len(ids), "setting ids must be unique"
    return grid


def psf_volume_um3(k: float, voxel_um: float = VOXEL_UM) -> float:
    """Volume of one effective PSF at multiplier k: 35 native voxels at k = 1, scaling as k^3."""
    return PSF_VOXELS_K1 * voxel_um ** 3 * k ** 3


def added_sigma_vox(k: float, voxel_um: float, fwhm_native_um=FWHM_NATIVE_UM) -> np.ndarray:
    """Per-axis Gaussian sigma (native voxels) that takes the native FWHM to k x native."""
    fn = np.asarray(fwhm_native_um, float)
    ft = k * fn
    return np.sqrt(np.maximum(ft ** 2 - fn ** 2, 0.0)) / FWHM_TO_SIGMA / voxel_um


def blur_resample(mask: np.ndarray, voxel_um: float, k: float, s: int,
                  fwhm_native_um=FWHM_NATIVE_UM, fill_holes: bool = True) -> tuple[np.ndarray, float]:
    """Steps 1-2: (filled) bool mask -> float32 field in [0, 1] at voxel edge s * voxel_um.

    Cavities are filled first, as everywhere else in the pipeline (TOMM20 marks the outer membrane).
    For s > 1 the far edges are cropped so each axis is divisible by s.
    """
    vol = (ndi.binary_fill_holes(mask) if fill_holes else mask).astype(np.float32)
    if k != 1.0:
        vol = ndi.gaussian_filter(vol, sigma=added_sigma_vox(k, voxel_um, fwhm_native_um), mode="constant")
    if s > 1:
        vol = vol[tuple(slice(0, (n // s) * s) for n in vol.shape)]
        vol = downscale_local_mean(vol, (s, s, s)).astype(np.float32)
    return vol, s * voxel_um


def volume_tau(field: np.ndarray, voxel_um_out: float, native_volume_um3: float) -> float:
    """Threshold whose superlevel set best matches the native volume (n = V / voxel^3 voxels).

    Fields with symmetry have many tied values, so `field >= v_n` (v_n the n-th largest) can keep far more
    than n voxels. Of the two candidates, v_n (keep the ties) and the next value above it (drop them),
    return the one whose voxel count is closer to n. Symmetric, unlike breaking ties by voxel index.
    """
    n = int(round(native_volume_um3 / voxel_um_out ** 3))
    flat = field.ravel()
    if n <= 0:
        return np.inf
    if n >= flat.size:
        return float(flat.min())
    vn = flat[np.argpartition(flat, flat.size - n)[flat.size - n]]
    n_keep = int((flat >= vn).sum())
    above = flat[flat > vn]
    if above.size == 0:
        return float(vn)
    return float(vn) if abs(n_keep - n) <= abs(above.size - n) else float(above.min())


def finish(field: np.ndarray, voxel_um_out: float, setting: Setting, native_volume_um3: float | None = None) -> np.ndarray:
    """Steps 3-5 on a `blur_resample` field: threshold, label, size-filter, relabel 1..n.

    tau_mode "vol" needs native_volume_um3 (volume of the filled native mask). Ties at the threshold can
    make the kept volume slightly larger than native.
    """
    if setting.tau_mode == "vol":
        if native_volume_um3 is None:
            raise ValueError("tau_mode='vol' needs native_volume_um3")
        tau = volume_tau(field, voxel_um_out, native_volume_um3)
    else:
        tau = setting.tau
    binary = (field >= tau) & (field > 0)
    # holes were filled before blurring; refilling here would let tau change the mask volume
    labels, n = label_components(binary, setting.conn, fill_holes=False)
    if setting.min_psf > 0 and n:
        vox_um3 = voxel_um_out ** 3
        n_vox = np.bincount(labels.ravel(), minlength=n + 1)
        small = n_vox * vox_um3 < setting.min_psf * psf_volume_um3(setting.k)
        small[0] = True
        labels[small[labels]] = 0
        labels = relabel_sequential(labels)[0]
    return labels.astype(np.int32)


def degrade_mask(mask: np.ndarray, voxel_um: float, setting: Setting,
                 fwhm_native_um=FWHM_NATIVE_UM) -> tuple[np.ndarray, float]:
    """Native bool mask -> (labels int32, voxel_um_out). See module docstring for the steps."""
    field, vox = blur_resample(mask, voxel_um, setting.k, setting.s, fwhm_native_um)
    v0 = float(ndi.binary_fill_holes(mask).sum()) * voxel_um ** 3 if setting.tau_mode == "vol" else None
    return finish(field, vox, setting, v0), vox
