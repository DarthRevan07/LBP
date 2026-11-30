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


def skeletonize_mask(mask: np.ndarray, fill_holes: bool = True, smooth: bool = False) -> np.ndarray:
    """Boolean (Z, Y, X) mask -> boolean 1-voxel-thick skeleton (skimage >= 0.23 thins 3D directly).

    Cavities are filled first: TOMM20 marks the outer membrane, and a hollow shell skeletonises into a
    surface full of spurious cycles. `smooth` applies a radius-1 binary opening first. It is off by default
    because the sweep needs one skeleton component per mask component (26-connectivity), and opening deletes
    or splits structures that are only 1-2 voxels thick, which degraded masks often are.
    """
    from skimage.morphology import ball, binary_opening, skeletonize

    m = ndi.binary_fill_holes(mask) if fill_holes else mask.astype(bool)
    if smooth:
        m = binary_opening(m, ball(1))
    return skeletonize(m).astype(bool)


def skeleton_to_graph(skeleton: np.ndarray, voxel_size_um: float, mask: np.ndarray | None = None,
                      labels: np.ndarray | None = None) -> MitoGraph:
    """Skeleton -> MitoGraph: nodes = skan endpoints and junctions, edges = skan branches (arc length, um).

    * branch_type 3 (isolated cycle) has src == dst and becomes a self-loop.
    * Skeleton components without any branch (single voxels) become isolated degree-0 nodes, so that the
      graph has one component per skeleton component.
    * With `mask`, widths are 2 x EDT(mask) in um: per edge the mean along the branch path, per node the
      value at the node voxel (meta["node_width"]).
    * With `labels` (the mask's component labels), meta["node_comp"] is the label at each node voxel.
    Node positions are in um, (z, y, x). meta["node_voxel"] keeps the voxel index of each node.
    """
    import skan

    vox = float(voxel_size_um)
    edt = ndi.distance_transform_edt(ndi.binary_fill_holes(mask), sampling=vox) if mask is not None else None
    pos_vox, edges, length, width = [], np.zeros((0, 2), int), np.zeros(0), np.zeros(0)
    if skeleton.any():
        sk = skan.Skeleton(skeleton.astype(bool), spacing=vox)
        df = skan.summarize(sk, separator="_")
        if len(df):
            ids, inv = np.unique(np.r_[df.node_id_src.to_numpy(), df.node_id_dst.to_numpy()], return_inverse=True)
            edges = inv.reshape(2, -1).T.copy()
            length = df.branch_distance.to_numpy(float)
            src = df[[f"image_coord_src_{i}" for i in range(3)]].to_numpy()
            dst = df[[f"image_coord_dst_{i}" for i in range(3)]].to_numpy()
            node_vox = np.zeros((ids.size, 3))
            node_vox[edges[:, 0]] = src
            node_vox[edges[:, 1]] = dst
            pos_vox = list(node_vox)
            if edt is not None:
                width = np.array([2 * edt[tuple(sk.path_coordinates(i).astype(int).T)].mean() for i in range(len(df))])
        # skeleton components that skan returned no branch for (single voxels)
        sk_lab, n_sk = ndi.label(skeleton, structure=ndi.generate_binary_structure(3, 3))
        covered = set(sk_lab[tuple(np.rint(np.asarray(pos_vox)).astype(int).T)].tolist()) if pos_vox else set()
        for lab_id, sl in enumerate(ndi.find_objects(sk_lab), start=1):
            if lab_id not in covered:
                pt = np.argwhere(sk_lab[sl] == lab_id)[0] + [x.start for x in sl]
                pos_vox.append(pt.astype(float))
    pv = np.asarray(pos_vox, float).reshape(-1, 3)
    iv = np.rint(pv).astype(int)
    meta = {"voxel_size_um": vox, "node_voxel": iv}
    if edt is not None:
        meta["node_width"] = 2 * edt[tuple(iv.T)] if len(iv) else np.zeros(0)
    if labels is not None:
        meta["node_comp"] = labels[tuple(iv.T)] if len(iv) else np.zeros(0, int)
    return MitoGraph(pos=pv * vox, edges=edges.astype(int), edge_length=length,
                     edge_width=width if edt is not None else None, meta=meta)


def _node_meta_keys(g: MitoGraph) -> list[str]:
    return [k for k, v in g.meta.items() if k.startswith("node_") and isinstance(v, np.ndarray) and len(v) == g.n_nodes]


def _rebuild(g: MitoGraph, keep_nodes: np.ndarray, edges: np.ndarray, length, width, extra_meta=None) -> MitoGraph:
    """New graph on the subset `keep_nodes` (old ids), with `edges` given in old ids; carries node_* meta."""
    remap = -np.ones(g.n_nodes, int)
    remap[keep_nodes] = np.arange(len(keep_nodes))
    e = remap[np.asarray(edges, int).reshape(-1, 2)] if len(edges) else np.zeros((0, 2), int)
    assert (e >= 0).all(), "edge endpoint dropped"
    meta = {k: v for k, v in g.meta.items() if k not in _node_meta_keys(g)}
    for k in _node_meta_keys(g):
        meta[k] = g.meta[k][keep_nodes]
    meta.update(extra_meta or {})
    w = None if g.edge_width is None else np.asarray(width, float)
    return MitoGraph(pos=g.pos[keep_nodes], edges=e, edge_length=np.asarray(length, float), edge_width=w, meta=meta)


def _degree(g: MitoGraph) -> np.ndarray:
    return np.bincount(np.asarray(g.edges, int).ravel(), minlength=g.n_nodes)  # a self-loop counts 2


def prune_spurs(g: MitoGraph, min_tip_length_um: float) -> MitoGraph:
    """Remove tip edges (one end degree 1, the other degree >= 3) shorter than the threshold; simplified result.

    Threshold per spur = max(min_tip_length_um, local tube radius at its junction), the radius coming from
    meta["node_width"] / 2 when available. Iterates (with simplify between passes) until nothing changes.
    Tip-tip edges are never touched (small fragments are biology), and at a junction at most deg - 2
    spurs are removed per pass, shortest first, so a small star collapses to a tip-tip edge instead of
    vanishing. The number of removed edges is added to meta["n_pruned"].
    """
    n_pruned = int(g.meta.get("n_pruned", 0))
    g = simplify_graph(g)
    while True:
        deg = _degree(g)
        e = np.asarray(g.edges, int).reshape(-1, 2)
        L = np.asarray(g.edge_length, float)
        rad = g.meta["node_width"] / 2 if "node_width" in _node_meta_keys(g) else np.zeros(g.n_nodes)
        drop = np.zeros(len(e), bool)
        cands: dict[int, list[tuple[float, int]]] = {}
        for i, (u, v) in enumerate(e):
            if u == v:
                continue
            for tip, junc in ((u, v), (v, u)):
                if deg[tip] == 1 and deg[junc] >= 3 and L[i] < max(min_tip_length_um, rad[junc]):
                    cands.setdefault(junc, []).append((L[i], i))
        for junc, lst in cands.items():
            for _, i in sorted(lst)[: max(deg[junc] - 2, 0)]:
                drop[i] = True
        if not drop.any():
            break
        n_pruned += int(drop.sum())
        keep_e = ~drop
        tips_removed = {int(t) for i in np.flatnonzero(drop) for t in e[i] if deg[t] == 1}
        keep_n = np.array([n for n in range(g.n_nodes) if n not in tips_removed], int)
        w = g.edge_width[keep_e] if g.edge_width is not None else None
        g = simplify_graph(_rebuild(g, keep_n, e[keep_e], L[keep_e], w))
    g.meta["n_pruned"] = n_pruned
    return g


def merge_close_junctions(g: MitoGraph, radius_um: float) -> MitoGraph:
    """Contract every edge between two distinct degree>=3 nodes whose length is < radius_um.

    Junction blobs from skeletonisation become one node at the centroid of the merged nodes, weighted by
    their incident edge length. Edges that become self-loops are kept only if they are at least radius_um
    long (a real tubule closing on the junction); shorter ones are part of the blob and are dropped, so a
    blob's internal triangle does not count as a cycle. Parallel edges are kept.
    """
    deg = _degree(g)
    e = np.asarray(g.edges, int).reshape(-1, 2)
    L = np.asarray(g.edge_length, float)
    parent = np.arange(g.n_nodes)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    contract = (e[:, 0] != e[:, 1]) & (deg[e[:, 0]] >= 3) & (deg[e[:, 1]] >= 3) & (L < radius_um)
    if not contract.any():
        return g
    for i in np.flatnonzero(contract)[np.argsort(L[contract])]:
        a, b = find(e[i, 0]), find(e[i, 1])
        if a != b:
            parent[max(a, b)] = min(a, b)
    root = np.array([find(x) for x in range(g.n_nodes)])
    new_e = root[e]
    keep = ~contract & ~((new_e[:, 0] == new_e[:, 1]) & (e[:, 0] != e[:, 1]) & (L < radius_um))
    keep_n = np.unique(root)
    # centroid of each merged group weighted by incident length (equal weights if all zero)
    inc = np.bincount(e.ravel(), weights=np.repeat(L, 2), minlength=g.n_nodes) + 1e-12
    pos = g.pos.copy()
    for r in keep_n:
        members = np.flatnonzero(root == r)
        if members.size > 1 and np.isfinite(g.pos[members]).all():
            pos[r] = np.average(g.pos[members], axis=0, weights=inc[members])
    g2 = MitoGraph(pos=pos, edges=g.edges, edge_length=g.edge_length, edge_width=g.edge_width, meta=dict(g.meta))
    if "node_width" in _node_meta_keys(g):
        nw = g.meta["node_width"].astype(float).copy()
        for r in keep_n:
            nw[r] = nw[root == r].max()
        g2.meta["node_width"] = nw
    w = g.edge_width[keep] if g.edge_width is not None else None
    return _rebuild(g2, keep_n, new_e[keep], L[keep], w, {"n_junctions_merged": int(g.n_nodes - keep_n.size)})


def simplify_graph(g: MitoGraph) -> MitoGraph:
    """Contract every degree-2 node, summing edge lengths (length-weighted mean of widths).

    Invariants that must hold (tested):
      * total length sum(edge_length) is unchanged,
      * number of connected components is unchanged,
      * cycle rank beta_1 = E - V + C is unchanged,
      * no node of degree 2 remains, except one anchor per isolated loop.
    """
    e = np.asarray(g.edges, int).reshape(-1, 2)
    L = np.asarray(g.edge_length, float)
    W = np.asarray(g.edge_width, float) if g.edge_width is not None else np.zeros(len(e))
    deg = _degree(g)
    anchor = deg != 2
    inc = [[] for _ in range(g.n_nodes)]
    for i, (u, v) in enumerate(e):
        inc[u].append(i)
        inc[v].append(i)
    used = np.zeros(len(e), bool)
    out_e, out_l, out_w = [], [], []

    def other(i, x):
        return e[i, 1] if e[i, 0] == x else e[i, 0]

    def trace(start, i):
        used[i] = True
        length, wl = L[i], W[i] * L[i]
        prev, cur = i, other(i, start)
        while not anchor[cur]:
            nxt = inc[cur][0] if inc[cur][0] != prev else inc[cur][1]
            used[nxt] = True
            length += L[nxt]
            wl += W[nxt] * L[nxt]
            prev, cur = nxt, other(nxt, cur)
        out_e.append((start, cur))
        out_l.append(length)
        out_w.append(wl / length if length > 0 else W[i])

    for a in np.flatnonzero(anchor):
        for i in inc[a]:
            if not used[i]:
                trace(a, i)
    for i in range(len(e)):  # remaining edges lie on isolated loops of degree-2 nodes
        if not used[i]:
            anchor[e[i, 0]] = True
            trace(e[i, 0], i)
    keep_n = np.flatnonzero(anchor)
    return _rebuild(g, keep_n, np.asarray(out_e, int).reshape(-1, 2), out_l, out_w)


def graph_from_mask(mask: np.ndarray, voxel_size_um: float, min_tip_length_um: float = 0.5, junction_radius_um: float = 0.3,
                    labels: np.ndarray | None = None) -> MitoGraph:
    """Compose: fill holes -> skeletonize -> skeleton_to_graph -> merge_close_junctions -> prune_spurs -> simplify."""
    filled = ndi.binary_fill_holes(mask)
    g = skeleton_to_graph(skeletonize_mask(filled, fill_holes=False), voxel_size_um, mask=filled, labels=labels)
    g = merge_close_junctions(simplify_graph(g), junction_radius_um)
    return simplify_graph(prune_spurs(g, min_tip_length_um))
