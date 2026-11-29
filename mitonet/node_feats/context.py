"""Where each node sits inside its cell (group `context`), from the nucleus and membrane masks.

Graph node positions are in the crop frame (um, z y x) of the Allen segmentation TIFF, so the masks
can be sampled directly at round(pos / voxel).

  d_nuc_um        signed distance to the nuclear surface (negative inside the nucleus)
  d_mem_um        distance to the cell boundary (0 outside the membrane mask)
  radial          |p - c_nuc| / (|p - c_nuc| + d_mem): 0 at the nucleus centre, 1 at the membrane
  height          (z - z_min) / (z_max - z_min) of the cell: apical vs basal (cells sit on glass)
  axis1, axis2    |projection on the cell's 1st / 2nd lateral principal axis| / that axis's half-length
                  (sign-free, so the frame does not need an orientation)
  dz_nuc, dr_nuc  axial and lateral offset from the nucleus centroid / cell lateral radius

For M6M7_complete the "cell" is the daughter pair and the nucleus centroid is that of both DNA masses.
All features are invariant to rotations about z and to translations; raw coordinates are kept in
Data.pos for geometric models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def cell_frame(masks: dict, vox: float) -> dict:
    dna, mem = masks["dna"], masks["membrane"]
    edt_dna_out = ndi.distance_transform_edt(~dna) * vox
    edt_dna_in = ndi.distance_transform_edt(dna) * vox
    d_mem = ndi.distance_transform_edt(mem) * vox
    zc = np.argwhere(mem)[:: max(1, mem.sum() // 200_000)] * vox
    c_nuc = np.argwhere(dna).mean(0) * vox if dna.any() else zc.mean(0)
    xy = zc[:, 1:] - zc[:, 1:].mean(0)
    evals, evecs = np.linalg.eigh(np.cov(xy.T))
    order = np.argsort(evals)[::-1]
    axes = evecs[:, order].T  # rows: lateral principal axes in (y, x)
    proj = xy @ axes.T
    return {"signed_dna": edt_dna_out - edt_dna_in, "d_mem": d_mem, "c_nuc": c_nuc, "c_cell": zc.mean(0),
            "axes": axes, "half": np.abs(proj).max(0), "z_lo": zc[:, 0].min(), "z_hi": zc[:, 0].max(),
            "r_lat": np.sqrt(evals.max()) * 2, "vox": vox}


def context(nodes: pd.DataFrame, frame: dict) -> pd.DataFrame:
    pos = nodes[["z", "y", "x"]].to_numpy()
    shape = np.array(frame["signed_dna"].shape)
    i = np.clip(np.rint(pos / frame["vox"]).astype(int), 0, shape - 1)
    d_nuc = frame["signed_dna"][i[:, 0], i[:, 1], i[:, 2]]
    d_mem = frame["d_mem"][i[:, 0], i[:, 1], i[:, 2]]
    r = np.linalg.norm(pos - frame["c_nuc"], axis=1)
    lat = pos[:, 1:] - frame["c_cell"][1:]
    proj = np.abs(lat @ frame["axes"].T) / np.maximum(frame["half"], 1e-6)
    return pd.DataFrame({
        "d_nuc_um": d_nuc, "d_mem_um": d_mem, "radial": r / np.maximum(r + d_mem, 1e-6),
        "height": (pos[:, 0] - frame["z_lo"]) / max(frame["z_hi"] - frame["z_lo"], 1e-6),
        "axis1": proj[:, 0], "axis2": proj[:, 1],
        "dz_nuc": (pos[:, 0] - frame["c_nuc"][0]) / frame["r_lat"],
        "dr_nuc": np.linalg.norm(pos[:, 1:] - frame["c_nuc"][1:], axis=1) / frame["r_lat"],
    })


def cell_coords(nodes: pd.DataFrame, frame: dict) -> np.ndarray:
    """Node positions in a cell frame: origin at the nucleus centroid, lateral axes along the cell's
    principal axes (long axis first), all divided by the cell's lateral radius. Columns (z, a1, a2).
    The signs of a1/a2 are arbitrary (PCA), so train with random flips / rotations about z."""
    pos = nodes[["z", "y", "x"]].to_numpy() - frame["c_nuc"]
    lat = pos[:, 1:] @ frame["axes"].T
    return (np.c_[pos[:, 0], lat] / frame["r_lat"]).astype(np.float32)
