"""Stage 1: volume -> mask -> skeleton -> MitoGraph.

Most "biology" found in the later stages can come from here, so this stage
has the most tests. Three artefacts dominate the degree statistics:

  1. Anisotropy: skeletonising at dz = 4 dx produces staircase spurs. Resample first.
  2. Spurs: every bump on a tubule surface becomes a short tip branch. Prune by length.
  3. Junction clusters: a 3-way junction usually skeletonises into a small blob of
     several adjacent junction voxels, i.e. several nodes joined by ~0-length edges.
     Contract them, or the junction count is inflated.

Write each correction as its own function, so the write-up can report how
sensitive the results are to each threshold (spur length, junction merge radius).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .types import MitoGraph

# neighbours per voxel -> scipy.ndimage.generate_binary_structure rank
CONNECTIVITY = {6: 1, 18: 2, 26: 3}


def resample_isotropic(volume: np.ndarray, voxel_size_um: tuple[float, float, float], target_um: float | None = None, order: int = 1) -> tuple[np.ndarray, float]:
    """Resample a (Z, Y, X) volume to isotropic voxels of edge `target_um` (default: min(voxel_size_um)).

    Returns (resampled_volume, target_um). This is the resolution knob of the sensitivity sweep:
    a target coarser than the native voxel downsamples, a finer one upsamples.

    * Boolean masks are resampled as a [0, 1] field with linear interpolation and thresholded
      at 0.5, so tubes stay smooth instead of blocky (nearest-neighbour masks give spurs).
    * Downsampling first applies a Gaussian anti-aliasing filter, sigma = (factor - 1) / 2
      voxels per axis (the scikit-image `rescale` convention), so a coarser mask approximates
      what a coarser sampling would have recorded rather than a decimated subset.
    * Output voxels are exactly `target_um` (not rounded to fit the input extent, as
      `ndi.zoom` does), so volumes computed with the returned voxel size are unbiased. The
      output covers floor(extent / target_um) voxels per axis, dropping < 1 voxel at the far edge.
    """
    voxel = np.broadcast_to(np.asarray(voxel_size_um, float), (3,))
    target = float(voxel.min()) if target_um is None else float(target_um)
    step = target / voxel  # input voxels per output voxel, per axis
    if np.allclose(step, 1.0):
        return volume.copy(), target

    is_mask = volume.dtype == bool
    data = volume.astype(np.float32) if is_mask else volume
    sigma = np.where(step > 1, (step - 1) / 2, 0.0)
    if np.any(sigma > 0):
        data = ndi.gaussian_filter(data.astype(np.float32), sigma, mode="nearest")
    out_shape = np.maximum(np.floor(np.array(volume.shape) / step + 1e-9).astype(int), 1)
    # output voxel o has its centre at (o + 0.5) * target um, i.e. input index step * o + (step - 1) / 2
    out = ndi.affine_transform(data, step, offset=(step - 1) / 2, output_shape=tuple(out_shape),
                               order=1 if is_mask else order, mode="nearest")
    return (out >= 0.5 if is_mask else out), target


def label_components(mask: np.ndarray, connectivity: int = 26, fill_holes: bool = True) -> tuple[np.ndarray, int]:
    """Label connected components of a boolean (Z, Y, X) mask: the connectivity knob.

    connectivity = 6 (shared faces), 18 (+ shared edges) or 26 (+ shared corners). Higher
    connectivity can only merge components, so counts satisfy n(6) >= n(18) >= n(26), and every
    6-component lies inside one 26-component. Total volume does not depend on connectivity.

    fill_holes fills internal cavities first (TOMM20 marks the outer membrane). Holes are always
    defined with a 6-connected background, independent of `connectivity`: pairing the hole rule
    with the knob would change which voxels are filled, so the knob would alter the mask's volume
    as well as its grouping. Returns (labels, n_components) as from `scipy.ndimage.label`.
    """
    if connectivity not in CONNECTIVITY:
        raise ValueError(f"connectivity must be one of {sorted(CONNECTIVITY)}, got {connectivity}")
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    return ndi.label(mask, structure=ndi.generate_binary_structure(3, CONNECTIVITY[connectivity]))


def component_stats(mask: np.ndarray, voxel_size_um: float | tuple[float, float, float], connectivity: int = 26, fill_holes: bool = True) -> dict[str, float]:
    """Summary of the connected components of one mask, volumes in um^3."""
    labels, n = label_components(mask, connectivity, fill_holes)
    voxel_um3 = float(np.prod(np.broadcast_to(np.asarray(voxel_size_um, float), (3,))))
    vols = np.bincount(labels.ravel())[1:] * voxel_um3
    total = float(vols.sum())
    return {
        "n_components": int(n),
        "total_volume_um3": total,
        "largest_volume_um3": float(vols.max()) if n else 0.0,
        "largest_frac": float(vols.max() / total) if n else 0.0,
        "median_volume_um3": float(np.median(vols)) if n else 0.0,
    }


def component_sensitivity(mask: np.ndarray, voxel_size_um: float | tuple[float, float, float], connectivities=(6, 18, 26), target_voxels_um=(None,), fill_holes: bool = True) -> list[dict]:
    """Component statistics over a grid of resolution x connectivity, one dict per setting.

    target_voxels_um: isotropic voxel edges to resample to (None = native, i.e. min of voxel_size_um).
    """
    rows = []
    for target in target_voxels_um:
        m, vox = resample_isotropic(mask, voxel_size_um, target)
        for c in connectivities:
            rows.append({"voxel_um": vox, "connectivity": c, **component_stats(m, vox, c, fill_holes)})
    return rows


def segment_intensity(volume: np.ndarray, voxel_size_um: float, tubule_radius_um: float = 0.2) -> np.ndarray:
    """Intensity volume (already isotropic) -> boolean mitochondria mask.

    Only needed for raw fluorescence (Nellie yeast movie). Allen crops come pre-segmented,
    and the Viana yeast data comes as MitoGraph graphs.

    Hints
    -----
    * Baseline: a tubularity filter (`skimage.filters.sato` or `frangi`, with
      `sigmas` ~ tubule_radius_um / voxel_size_um * [0.5, 1, 1.5]), `black_ridges=False`,
      then `skimage.filters.threshold_otsu` and `skimage.morphology.remove_small_objects`.
    * Alternative: run Nellie itself (`pip install nellie`) and read its instance
      labels. For time series this is the better choice. Either way, keep the baseline,
      because the write-up has to say whether the conclusions depend on the segmenter.
    * Do NOT use `skimage.segmentation.clear_border` on whole-cell data: mitochondria
      touching the crop edge are part of the cell.
    """
    raise NotImplementedError


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    """Boolean (Z, Y, X) mask -> boolean 1-voxel-thick skeleton.

    Hints
    -----
    * `skimage.morphology.skeletonize(mask)` handles 3D directly in scikit-image >= 0.23
      (`skeletonize_3d` is deprecated). Verified on skimage 0.26.
    * Fill internal cavities first (`scipy.ndimage.binary_fill_holes`) -- TOMM20 marks the
      OUTER membrane, so thick mitochondria can segment as hollow shells, and a hollow
      shell skeletonises into a surface-like mess full of spurious cycles. This matters
      for beta_1.
    * Smooth the mask lightly before skeletonising (`binary_opening` with a radius-1 ball).
    """
    raise NotImplementedError


def skeleton_to_graph(skeleton: np.ndarray, voxel_size_um: float) -> MitoGraph:
    """Skeleton -> MitoGraph with junction/tip nodes and arc-length edges.

    Hints
    -----
    * `sk = skan.Skeleton(skeleton, spacing=voxel_size_um)`;
      `df = skan.summarize(sk, separator="_")` (skan 0.13: pass `separator` to avoid
      the deprecation warning). Columns used: `node_id_src`, `node_id_dst`,
      `branch_distance` (arc length in physical units), `branch_type`,
      `coord_src_{0,1,2}`, `coord_dst_{0,1,2}`, `skeleton_id`.
    * branch_type: 0 tip-tip, 1 tip-junction, 2 junction-junction, 3 isolated cycle.
      For type 3, src == dst, so this produces a self-loop. That is fine; see MitoGraph docs.
    * `node_id_*` index skeleton pixels, not compact 0..n-1 labels. Remap with
      `np.unique(..., return_inverse=True)`.
    * Width: `scipy.ndimage.distance_transform_edt(mask, sampling=voxel_size_um)` sampled
      along `sk.path_coordinates(i)` gives the local radius. Width = 2 * mean radius.
      (You need the mask too, so extend the signature.)
    """
    raise NotImplementedError


def prune_spurs(g: MitoGraph, min_tip_length_um: float) -> MitoGraph:
    """Remove tip edges (one endpoint of degree 1, the other of degree >= 3) shorter than the threshold.

    Removing a spur turns its junction into a degree-2 node, so call `simplify_graph`
    afterwards. Iterate until nothing changes (one pass can expose new spurs). Never
    delete a whole isolated component this way: tip-tip edges (both ends degree 1) are
    small fragments, i.e. biology, not spurs.

    Hint: a reasonable default is ~2x the optical resolution (~0.5 um for spinning-disk).
    Report a sweep over it in the write-up.
    """
    raise NotImplementedError


def merge_close_junctions(g: MitoGraph, radius_um: float) -> MitoGraph:
    """Contract every edge between two degree>=3 nodes whose length is < radius_um.

    Hints
    -----
    * networkx: `nx.contracted_nodes(G, u, v, self_loops=True)` on a MultiGraph keeps
      parallel edges. Place the merged node at the length-weighted centroid.
    * Contracting changes cycle counts only when a short edge closes a cycle
      (a short self-loop would appear). Decide whether to keep or drop those, and test it.
    """
    raise NotImplementedError


def simplify_graph(g: MitoGraph) -> MitoGraph:
    """Contract every degree-2 node, summing edge lengths (length-weighted mean of widths).

    Invariants that must hold (tested):
      * total length sum(edge_length) is unchanged,
      * number of connected components is unchanged,
      * cycle rank beta_1 = E - V + C is unchanged,
      * no node of degree 2 remains, except one anchor per isolated loop.
    """
    raise NotImplementedError


def graph_from_mask(mask: np.ndarray, voxel_size_um: float, min_tip_length_um: float = 0.5, junction_radius_um: float = 0.3) -> MitoGraph:
    """Compose: fill holes -> skeletonize -> skeleton_to_graph -> merge_close_junctions -> prune_spurs -> simplify."""
    raise NotImplementedError
