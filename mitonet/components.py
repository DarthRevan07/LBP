"""Per-component and per-cell tables for the resolution sweep (docs/SPEC_resolution_sweep.md, section 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

COMPONENT_COLS = ["comp_id", "n_vox", "vol_um3", "sub_psf", "centroid_z_um", "centroid_y_um", "centroid_x_um",
                  "extent_z_um", "extent_y_um", "extent_x_um", "d_nucleus_um"]


def component_table(labels: np.ndarray, voxel_um: float, psf_vol_um3: float,
                    dna_mask: np.ndarray | None = None, dna_edt: np.ndarray | None = None) -> pd.DataFrame:
    """One row per component of a label image (labels 1..n, 0 = background), lengths in um.

    extent_*: bounding-box size along each axis. d_nucleus_um: distance from the centroid voxel to
    the nearest dna-mask voxel (0 if the centroid lies inside the nucleus). `dna_mask` must be on the
    same grid as `labels` (downsample it the same way when s > 1); NaN if not given. Pass `dna_edt`
    (= `dna_distance(dna_mask, voxel_um)`) instead to reuse it across settings on the same grid.
    """
    n = int(labels.max())
    if n == 0:
        return pd.DataFrame(columns=COMPONENT_COLS)
    ids = np.arange(1, n + 1)
    nz = np.nonzero(labels)  # mitochondria are ~1% of a crop: work on labelled voxels only
    lv = labels[nz]
    n_vox = np.bincount(lv, minlength=n + 1)[1:]
    vol = n_vox * voxel_um ** 3
    cent = np.stack([np.bincount(lv, weights=c, minlength=n + 1)[1:] for c in nz], 1) / n_vox[:, None]
    boxes = ndi.find_objects(labels, max_label=n)
    ext = np.array([[(sl.stop - sl.start) for sl in b] for b in boxes], float) * voxel_um
    edt = dna_edt if dna_edt is not None else dna_distance(dna_mask, voxel_um)
    if edt is not None:
        idx = np.clip(np.rint(cent).astype(int), 0, np.array(labels.shape) - 1)
        d_nuc = edt[idx[:, 0], idx[:, 1], idx[:, 2]]
    else:
        d_nuc = np.full(n, np.nan)
    c_um = cent * voxel_um
    return pd.DataFrame({
        "comp_id": ids, "n_vox": n_vox, "vol_um3": vol, "sub_psf": vol < psf_vol_um3,
        "centroid_z_um": c_um[:, 0], "centroid_y_um": c_um[:, 1], "centroid_x_um": c_um[:, 2],
        "extent_z_um": ext[:, 0], "extent_y_um": ext[:, 1], "extent_x_um": ext[:, 2],
        "d_nucleus_um": d_nuc,
    })


def dna_distance(dna_mask: np.ndarray | None, voxel_um: float) -> np.ndarray | None:
    """Distance (um) from every voxel to the nearest dna voxel; None if there is no dna mask."""
    if dna_mask is None or not dna_mask.any():
        return None
    return ndi.distance_transform_edt(~dna_mask.astype(bool), sampling=voxel_um).astype(np.float32)


def cell_summary(comps: pd.DataFrame) -> dict[str, float]:
    """Volume-based per-cell summary of a component table (graph columns are added elsewhere).

    vw_mean_vol_um3 = sum v^2 / sum v (volume-weighted mean component volume);
    N_eff = (sum v)^2 / sum v^2 (effective number of components).
    """
    v = comps["vol_um3"].to_numpy(float)
    if v.size == 0:
        return {"V_mito_um3": 0.0, "n_comp": 0, "n_comp_above_psf": 0, "largest_share": np.nan,
                "vw_mean_vol_um3": np.nan, "N_eff": 0.0}
    tot, sq = v.sum(), (v ** 2).sum()
    return {"V_mito_um3": float(tot), "n_comp": int(v.size),
            "n_comp_above_psf": int((~comps["sub_psf"].to_numpy(bool)).sum()),
            "largest_share": float(v.max() / tot), "vw_mean_vol_um3": float(sq / tot), "N_eff": float(tot ** 2 / sq)}


def upsample_labels(labels: np.ndarray, s: int, shape: tuple[int, ...]) -> np.ndarray:
    """Nearest-neighbour upsampling of a coarse label image by s, zero-padded/cropped to `shape`."""
    up = labels
    for ax in range(labels.ndim):
        up = np.repeat(up, s, axis=ax)
    out = np.zeros(shape, labels.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(shape, up.shape))
    out[sl] = up[sl]
    return out


def lineage_table(native: np.ndarray, labels: np.ndarray, s: int = 1) -> pd.DataFrame:
    """Fate of each native (r0) component under a degraded setting, by voxel overlap.

    Per native component c (rules applied in this order):
      lost    no voxel of c overlaps any degraded component;
      merged  c's dominant target (largest overlap) also overlaps another native component;
      split   c overlaps >= 2 degraded components whose own dominant source is c;
      kept    otherwise.
    """
    if s > 1:
        labels = upsample_labels(labels, s, native.shape)
    n_nat, n_new = int(native.max()), int(labels.max())
    both = (native > 0) & (labels > 0)
    # sparse overlap counts (native id, new id) -> voxels
    pair = native[both].astype(np.int64) * (n_new + 1) + labels[both]
    keys, cnt = np.unique(pair, return_counts=True)
    src, dst = keys // (n_new + 1), keys % (n_new + 1)
    ov = pd.DataFrame({"src": src, "dst": dst, "n": cnt})

    nat_vox = np.bincount(native.ravel(), minlength=n_nat + 1)[1:]
    out = pd.DataFrame({"native_comp_id": np.arange(1, n_nat + 1), "native_n_vox": nat_vox})
    if ov.empty:
        out["target_comp_id"], out["n_targets"], out["overlap_frac"], out["lineage"] = 0, 0, 0.0, "lost"
        return out

    dom_tgt = ov.sort_values("n", ascending=False).drop_duplicates("src").set_index("src")
    dom_src = ov.sort_values("n", ascending=False).drop_duplicates("dst").set_index("dst")["src"]
    n_src_per_dst = ov.groupby("dst").size()
    owned = ov[ov["dst"].map(dom_src).to_numpy() == ov["src"].to_numpy()].groupby("src").size()
    n_tgt = ov.groupby("src").size()

    ids = out["native_comp_id"]
    tgt = ids.map(dom_tgt["dst"]).fillna(0).astype(int)
    out["target_comp_id"] = tgt
    out["n_targets"] = ids.map(n_tgt).fillna(0).astype(int)
    out["overlap_frac"] = ids.map(ov.groupby("src")["n"].sum()).fillna(0).to_numpy() / nat_vox
    merged = tgt.map(n_src_per_dst).fillna(0).to_numpy() > 1
    split = ids.map(owned).fillna(0).to_numpy() >= 2
    lost = tgt.to_numpy() == 0
    out["lineage"] = np.select([lost, merged, split], ["lost", "merged", "split"], "kept")
    return out


def mesh_genus(mask: np.ndarray, voxel_um: float = 1.0) -> dict[str, float]:
    """Surface area (um^2) and genus of a bool mask via marching cubes -> trimesh.

    Pads one voxel so surfaces close, fixes normals, and computes genus = sum over closed surfaces of
    (2 - chi) / 2. A filled solid's boundary has one surface per component (cavities add surfaces of their
    own), so fill holes first if the genus of the solid is wanted. Optional (--mesh): it is slow.
    """
    import trimesh
    from skimage.measure import marching_cubes

    if not mask.any():
        return {"area_um2": 0.0, "genus": 0.0, "n_surfaces": 0}
    vol = np.pad(mask.astype(np.float32), 1)
    verts, faces, _, _ = marching_cubes(vol, 0.5, spacing=(voxel_um,) * 3)
    mesh = trimesh.Trimesh(verts, faces, process=True)
    trimesh.repair.fix_normals(mesh)
    parts = mesh.split(only_watertight=False)
    genus = sum((2 - p.euler_number) / 2 for p in parts)
    return {"area_um2": float(mesh.area), "genus": float(genus), "n_surfaces": len(parts)}


def graph_tables(g, V_mito_um3: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Per-cell graph metrics, node table and edge table of a simplified MitoGraph (spec section 7).

    tip_fraction = n_tip / (n_tip + n_junction); mean_branch_length_um is length-weighted (sum l^2 / sum l);
    mean_width_um is the length-weighted mean edge width; tortuosity = arc length / endpoint distance
    (NaN for self-loops).
    """
    from .invariants import _component_of

    e = np.asarray(g.edges, int).reshape(-1, 2)
    L = np.asarray(g.edge_length, float)
    W = np.asarray(g.edge_width, float) if g.edge_width is not None else np.full(len(e), np.nan)
    deg = np.bincount(e.ravel(), minlength=g.n_nodes)
    comp = _component_of(g)
    C = int(comp.max() + 1) if g.n_nodes else 0
    tot = float(L.sum())
    n_j, n_t = int((deg >= 3).sum()), int((deg == 1).sum())
    per_cc = np.bincount(comp[e[:, 0]], weights=L, minlength=C) if len(e) else np.zeros(1)
    cyc = len(e) - g.n_nodes + C
    m = {"n_junction": n_j, "n_tip": n_t, "total_length_um": tot,
         "junctions_per_um": n_j / tot if tot > 0 else np.nan,
         "tip_fraction": n_t / (n_t + n_j) if n_t + n_j else np.nan,
         "cycle_rank": cyc, "cycle_rank_per_um3": cyc / V_mito_um3 if V_mito_um3 > 0 else np.nan,
         "mean_branch_length_um": float((L ** 2).sum() / tot) if tot > 0 else np.nan,
         "mean_width_um": float((W * L).sum() / tot) if tot > 0 else np.nan,
         "largest_cc_length_share": float(per_cc.max() / tot) if tot > 0 else np.nan,
         "n_pruned": int(g.meta.get("n_pruned", 0)), "n_graph_cc": C}
    nw = g.meta.get("node_width", np.full(g.n_nodes, np.nan))
    nodes = pd.DataFrame({"node_id": np.arange(g.n_nodes), "comp_id": g.meta.get("node_comp", np.zeros(g.n_nodes, int)),
                          "z": g.pos[:, 0], "y": g.pos[:, 1], "x": g.pos[:, 2], "degree": deg, "width": nw})
    with np.errstate(divide="ignore", invalid="ignore"):
        chord = np.linalg.norm(g.pos[e[:, 0]] - g.pos[e[:, 1]], axis=1) if len(e) else np.zeros(0)
        tort = np.where(e[:, 0] != e[:, 1], L / chord, np.nan) if len(e) else np.zeros(0)
    edges = pd.DataFrame({"u": e[:, 0], "v": e[:, 1], "length_um": L, "mean_width_um": W, "tortuosity": tort})
    return m, nodes, edges
