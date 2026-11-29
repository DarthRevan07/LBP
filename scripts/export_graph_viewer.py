"""Export representative cells x sweep settings as compact 3D data for the graph viewer page.

For each cell and each (k, conn) setting: the mitochondrial surface (decimated, coloured by connected
component), the skeleton as polylines, graph nodes (junctions / tips after merging and spur pruning) and
summary numbers. Per cell, coarse membrane and nucleus surfaces give context.

    .lbp/bin/python scripts/export_graph_viewer.py --cells 231131 231218 --out outputs/viz3d

Coordinates are in um, stored as uint16 at 1/100 um so files stay small (one .json per cell).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet import components as cp  # noqa: E402
from mitonet import degrade as dg  # noqa: E402
from mitonet import invariants as inv  # noqa: E402
from mitonet import preprocess as pp  # noqa: E402
from mitonet.io import load_allen_crop_seg  # noqa: E402
from mitonet.viz import skeleton_paths, surface  # noqa: E402,F401  (re-exported)

Q = 100.0  # quantisation: 1 unit = 0.01 um


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def pack_mesh(verts, faces):
    return {"v": b64(np.rint(verts * Q).astype(np.uint16)), "f": b64(faces.astype(np.uint32)), "nv": len(verts), "nf": len(faces)}


def export_cell(cell_id: int, path: str, stage: str, settings, gcfg) -> dict:
    vox = dg.VOXEL_UM
    masks, _ = load_allen_crop_seg(path, return_all=True)
    struct = masks["struct"]
    # crop everything to the membrane bounding box (+2 voxels) to keep coordinates small
    box = ndi.find_objects(masks["membrane"].astype(np.int8))[0]
    box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)
    struct = struct[box]
    mem_v, mem_f = surface(masks["membrane"][box], vox, 6000, step=2)
    dna_v, dna_f = surface(masks["dna"][box], vox, 4000, step=2)
    out = {"cell_id": int(cell_id), "stage": stage, "voxel_um": vox, "q": Q, "shape_um": [n * vox for n in struct.shape],
           "membrane": pack_mesh(mem_v, mem_f), "nucleus": pack_mesh(dna_v, dna_f), "settings": []}
    fields = {}
    for st in settings:
        if st.k not in fields:
            fields[st.k] = dg.blur_resample(struct, vox, st.k, 1)
        field, vox_out = fields[st.k]
        lab = dg.finish(field, vox_out, st)
        # relabel by size rank (1 = largest) so a piece keeps its colour across panels where it survives
        sizes = np.bincount(lab.ravel())[1:]
        rank = np.zeros(sizes.size + 1, lab.dtype)
        rank[1 + np.argsort(-sizes, kind="stable")] = np.arange(1, sizes.size + 1)
        lab = rank[lab]
        mask = lab > 0
        v, f = surface(mask, vox_out, 30000)
        vl = vertex_labels(v, lab, vox_out)
        g = pp.graph_from_mask(mask, vox_out, gcfg["min_tip_length_um"], gcfg["junction_radius_um"], labels=lab)
        m, nodes, _ = cp.graph_tables(g, float(mask.sum()) * vox_out ** 3)
        paths = skeleton_paths(mask, vox_out)
        pts = np.concatenate(paths) if paths else np.zeros((0, 3))
        lens = np.array([len(p) for p in paths], np.uint32)
        vols = np.bincount(lab.ravel())[1:] * vox_out ** 3
        out["settings"].append({
            "setting_id": st.setting_id, "k": st.k, "conn": st.conn,
            "mesh": pack_mesh(v, f), "vlabel": b64(vl.astype(np.uint16)),
            "skel": {"p": b64(np.rint(pts * Q).astype(np.uint16)), "len": b64(lens)},
            "nodes": {"p": b64(np.rint(g.pos * Q).astype(np.uint16)), "deg": b64(nodes.degree.to_numpy().astype(np.uint8))},
            "stats": {"n_comp": int(lab.max()), "V_mito_um3": float(vols.sum()),
                      "largest_share": float(vols.max() / vols.sum()) if vols.size else 0.0,
                      "n_junction": m["n_junction"], "n_tip": m["n_tip"], "cycle_rank": int(m["cycle_rank"]),
                      "total_length_um": m["total_length_um"], "mean_width_um": m["mean_width_um"],
                      "beta0_graph": int(inv.betti_numbers(g)[0])},
        })
        print(f"  {cell_id} {st.setting_id}: {lab.max()} comps, {len(f)} faces, {len(paths)} skeleton paths", flush=True)
    return out


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", type=int, default=[231131, 231218])
    ap.add_argument("--out", default=str(ROOT / "outputs/viz3d"))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    settings = dg.settings_grid(cfg["grid"], stress=False, volpres=False)
    cells = pd.read_csv(ROOT / cfg["paths"]["cells_csv"]).set_index("CellId")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for cid in a.cells:
        path = next((ROOT / cfg["paths"]["downloads"]).glob(f"{cid}_*.ome.tif"))
        d = export_cell(cid, str(path), cells.loc[cid, "cell_stage"], settings, cfg["graphs"])
        (out / f"cell_{cid}.json").write_text(json.dumps(d))
        index.append({"cell_id": cid, "stage": d["stage"], "file": f"cell_{cid}.json"})
    (out / "index.json").write_text(json.dumps(index))
    print("wrote", out)


if __name__ == "__main__":
    main()
