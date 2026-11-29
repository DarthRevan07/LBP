"""Unlabelled multi-resolution cell graphs for self-supervised training (mitonet.ssl).

For every cell with a graph shard and a segmentation TIFF (all stages, all interphase cells): the raw skeleton at
each resolution setting (k = 1, 1.4, 2 at 26-connectivity), 8 static node features, cell-frame coordinates (views are made at training
time by mitonet.ssl.views). Stage labels are stored only for evaluation; training never reads them.

    .lbp/bin/python scripts/build_ssl_dataset.py                       # all cells, 3 settings
    .lbp/bin/python scripts/build_ssl_dataset.py --limit 50 --name ssl_smoke

Writes outputs/learn/datasets/<name>/{cells.pt, cells.csv, build.json}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.degrade import VOXEL_UM  # noqa: E402
from mitonet.graphs import STAGES, load_graph  # noqa: E402
from mitonet.io import load_allen_crop_seg  # noqa: E402
from mitonet.node_feats.context import cell_coords, cell_frame, context  # noqa: E402
from mitonet.ssl.views import STATIC  # noqa: E402

SETTINGS = ["k1_t0.5_s1_c26_m0_struct", "k1.4_t0.5_s1_c26_m0_struct", "k2_t0.5_s1_c26_m0_struct"]


def one_cell(cell_id: int, tif: Path, shards: Path, settings: list[str]):
    masks, _ = load_allen_crop_seg(tif, return_all=True)
    frame = cell_frame(masks, VOXEL_UM)
    out = {}
    for s in settings:
        nodes, edges = load_graph(shards, cell_id, s)
        if len(nodes) == 0:
            return None
        ctx = context(nodes, frame)
        u, v = edges.u.to_numpy(np.int64), edges.v.to_numpy(np.int64)
        w = nodes.width.to_numpy(float)
        ew = edges.mean_width_um.to_numpy(float)
        static = np.c_[np.where(np.isfinite(w), w, np.nanmedian(w)), np.zeros(len(nodes)),
                       ctx[["d_nuc_um", "d_mem_um", "height", "axis1", "axis2", "dr_nuc"]].to_numpy(float)]
        out[s] = {"pos": nodes[["z", "y", "x"]].to_numpy(np.float32), "coords": cell_coords(nodes, frame),
                  "static": np.nan_to_num(static).astype(np.float32), "u": u, "v": v,
                  "length": edges.length_um.to_numpy(float), "ewidth": np.where(np.isfinite(ew), ew, np.nanmedian(ew) if len(ew) else 0.3),
                  "tort": np.where(u == v, 1.0, edges.tortuosity.fillna(1.0).to_numpy(float))}
    return out


def main(argv=None):
    import pandas as pd
    import torch
    import yaml
    from joblib import Parallel, delayed
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    from mitonet.graph_feats import build_table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="ssl")
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--limit", type=int, default=None, help="first N cells (smoke tests)")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--shards", default=str(ROOT / "outputs/sweep/shards"))
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    tifs = {int(p.name.split("_")[0]): p for p in (ROOT / cfg["paths"]["downloads"]).glob("*.ome.tif")}
    cells = build_table(Path(a.shards), SETTINGS[0])
    cells = cells[cells.cell_id.isin(list(tifs))].sample(frac=1, random_state=0).reset_index(drop=True)
    if a.limit:
        cells = cells.head(a.limit)
    out = ROOT / "outputs/learn/datasets" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = []
    cols = [SpinnerColumn("dots"), TextColumn("[bold]building SSL cells"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn()]
    with Progress(*cols) as prog:
        task = prog.add_task("b", total=len(cells))
        gen = Parallel(n_jobs=a.n_jobs, return_as="generator")(
            delayed(one_cell)(int(c), tifs[int(c)], Path(a.shards), a.settings) for c in cells.cell_id)
        for r in gen:
            res.append(r)
            prog.advance(task)
    keep = np.array([r is not None for r in res])
    cells = cells[keep].reset_index(drop=True)
    data = [{"cell_id": int(c.cell_id), "fov_id": int(c.fov_id), "y": STAGES.index(c.stage), "V_cell_um3": float(c.V_cell_um3),
             "settings": r} for c, r in zip(cells.itertuples(), [r for r in res if r is not None])]
    torch.save(data, out / "cells.pt")
    cells[["cell_id", "stage", "fov_id", "V_cell_um3"]].to_csv(out / "cells.csv", index=False)
    (out / "build.json").write_text(json.dumps({"settings": a.settings, "n_cells": len(data), "dropped": int((~keep).sum()),
                                                "static_features": STATIC, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
    print(f"wrote {out}: {len(data)} cells x {len(a.settings)} settings in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
