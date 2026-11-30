"""Stage 0: raw files -> arrays with physical units.

Three sources, three loaders. Every loader returns physical voxel sizes; never let a
voxel index leak downstream (your 2024 notebook built geometry on raw voxel indices).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import MitoGraph


ALLEN_SEG_CHANNELS = ("dna", "membrane", "membrane_roof", "struct", "struct_roof")
ALLEN_VOXEL_UM = 0.108333  # manifest scale_micron; the TIFF physical sizes are not trusted


def load_allen_crop_seg(path: str | Path, channel: str | int = "struct", voxel_um: float = ALLEN_VOXEL_UM,
                        return_all: bool = False):
    """Load one Allen WTC-11 single-cell segmentation crop and return the mitochondria mask.

    Returns (mask, voxel_size_um) with mask a (Z, Y, X) bool array and voxel_size_um = (dz, dy, dx);
    with return_all=True, (dict channel_name -> bool mask, voxel_size_um) for all five channels.

    The crops are ZCYX uint8 0/255. Their OME metadata names the channels only "C:0".."C:4", so the
    names cannot be asserted from the file; the order is the dataset's documented one,
    (dna, membrane, membrane_roof, struct, struct_roof). Voxel size comes from the manifest
    (scale_micron = 0.108333 um isotropic), not from the TIFF.
    """
    import tifffile

    arr = tifffile.imread(str(path))
    if arr.ndim != 4 or arr.shape[1] != len(ALLEN_SEG_CHANNELS):
        raise ValueError(f"{path}: expected ZCYX with {len(ALLEN_SEG_CHANNELS)} channels, got shape {arr.shape}")
    vox = (voxel_um, voxel_um, voxel_um)
    if return_all:
        return {name: arr[:, i] > 0 for i, name in enumerate(ALLEN_SEG_CHANNELS)}, vox
    c = ALLEN_SEG_CHANNELS.index(channel) if isinstance(channel, str) else int(channel)
    return arr[:, c] > 0, vox


def load_nellie_timeseries(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float], float]:
    """Load an OME-TIFF time series such as Nellie's `sample_data/yeast_3d_mitochondria.ome.tif`.

    Returns
    -------
    movie : (T, Z, Y, X) intensity array.
    voxel_size_um : (dz, dy, dx).
    dt_s : frame interval in seconds.

    Hints
    -----
    * `tifffile.TiffFile(path)`: `.asarray()` gives the data, `.ome_metadata` the XML.
      Parse it with `xml.etree.ElementTree`. The tags you need on `<Pixels>` are
      PhysicalSizeX/Y/Z and TimeIncrement.
    * Expected for the Nellie sample (verified 2026-11-20): shape (30, 17, 192, 279), uint16,
      dx = dy = 0.0655 um, dz = 0.25 um, dt = 4.54 s. Strongly anisotropic, and the whole
      movie is only ~2.3 min. Budget for both in preprocessing and in the ergodicity claims.
    """
    raise NotImplementedError


def load_mitograph(gnet_path: str | Path, coo_path: str | Path | None = None) -> MitoGraph:
    """Parse MitoGraph output (the format of the Viana et al. 2020 yeast data) into a MitoGraph.

    Format (MitoGraph README): `.gnet` -- the first line is the number of nodes, then one
    edge per line, starting `node_i node_j`. `.coo` -- xyz coordinates of nodes, one per
    line, in the same order.

    Hints
    -----
    * Inspect one file with `head` before writing the parser. Recent MitoGraph versions
      write extra columns after `node_i node_j` (edge length in um among them). Find out
      which column is which, and say so in a comment.
    * `np.loadtxt(..., skiprows=1)` for .gnet, `np.loadtxt` for .coo.
    * MitoGraph keeps degree-2 nodes. Run `preprocess.simplify_graph` on the result so
      that MitoGraph-derived and skan-derived graphs follow identical conventions.
      Otherwise every degree statistic is confounded with data source.
    * If .gnet has no length column, use the Euclidean distance as a fallback, and note
      it -- it underestimates arc length.
    """
    raise NotImplementedError
