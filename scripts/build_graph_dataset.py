"""Build a dataset of cell graphs + per-cell heuristic features for the learning scripts.

Cells: every cell with a graph shard and a segmentation TIFF, optionally capped per stage (seeded draw)
and per field of view. For each cell:
  * one PyG graph (native resolution, 26-connectivity): node features of every group (columns
    "<group>__<feature>"), cell-frame coordinates `coords`, edge features, label;
  * one row of graph-level heuristic features (mitonet.graph_feats).

    .lbp/bin/python scripts/build_graph_dataset.py --name pilot --per-stage 30 --max-per-fov 2
    .lbp/bin/python scripts/build_graph_dataset.py --name full --per-stage M0=1500 --n-jobs 8   # all mitotic cells
    (or let scripts/run_full.py build it from configs/learn/full_run.yaml)

Writes outputs/learn/datasets/<name>/{graphs.pt, cells.csv, heuristic.csv, feature_names.json, build.json}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.degrade import VOXEL_UM  # noqa: E402
from mitonet.graph_feats import build_table  # noqa: E402
from mitonet.graphs import R0_SETTING, STAGES, load_graph, to_pyg  # noqa: E402
from mitonet.io import load_allen_crop_seg  # noqa: E402
from mitonet.node_feats import ALL_GROUPS, build_node_features, edge_features  # noqa: E402
from mitonet.node_feats.context import cell_coords, cell_frame  # noqa: E402


def stage_cap(per_stage, stage):
    """per_stage: None (all), an int (same cap for every stage) or a dict {stage: cap or None}."""
    if per_stage is None:
        return None
    if isinstance(per_stage, dict):
        return per_stage.get(stage)
    return int(per_stage)


def pick_cells(cells: pd.DataFrame, per_stage, max_per_fov, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for st in STAGES:
        g = cells[cells.stage == st].sample(frac=1, random_state=int(rng.integers(1 << 31)))
        if max_per_fov:
            g = g.groupby("fov_id", sort=False).head(max_per_fov)
        cap = stage_cap(per_stage, st)
        out.append(g if cap is None else g.head(cap))
    return pd.concat(out, ignore_index=True)


def one_cell(row: dict, shards: Path, tif: Path, setting: str):
    import torch

    masks, _ = load_allen_crop_seg(tif, return_all=True)
    frame = cell_frame(masks, VOXEL_UM)
    nodes, edges = load_graph(shards, row["cell_id"], setting)
    if len(nodes) == 0:
        return None
    X = build_node_features(nodes, edges, ALL_GROUPS, frame=frame)
    d = to_pyg(nodes, edges, X.to_numpy(np.float32), edge_features(edges), y=STAGES.index(row["stage"]))
    d.coords = torch.as_tensor(cell_coords(nodes, frame))
    d.cell_id = int(row["cell_id"])
    d.fov_id = int(row["fov_id"])
    return d, list(X.columns)


def build(name: str, per_stage=None, max_per_fov=None, setting: str = R0_SETTING, seed: int = 0, n_jobs: int = 8,
          shards: str | Path = ROOT / "outputs/sweep/shards", force: bool = False, console=None) -> Path:
    """Build (or reuse) outputs/learn/datasets/<name>. Returns the dataset directory."""
    import torch
    import yaml
    from joblib import Parallel, delayed
    from rich.console import Console
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    con = console or Console()
    out = ROOT / "outputs/learn/datasets" / name
    params = {"per_stage": per_stage, "max_per_fov": max_per_fov, "setting": setting, "seed": seed}
    if (out / "graphs.pt").exists() and not force:
        old = json.loads((out / "build.json").read_text()).get("params") if (out / "build.json").exists() else None
        if old is not None and old != params:
            raise RuntimeError(f"{out} was built with {old}, config asks for {params}: use another name or force")
        con.print(f"[dim]dataset {name}: reusing {out}[/]")
        return out

    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    tifs = {int(p.name.split("_")[0]): p for p in (ROOT / cfg["paths"]["downloads"]).glob("*.ome.tif")}
    with con.status("[bold]reading graph-level features from the sweep shards..."):
        table = build_table(shards, setting)
    table = table[table.cell_id.isin(list(tifs))]
    cells = pick_cells(table, per_stage, max_per_fov, seed)
    con.print("cells per stage: " + ", ".join(f"{s} {int((cells.stage == s).sum())}" for s in STAGES))

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cols = [SpinnerColumn("dots"), TextColumn("[bold]building graphs"), BarColumn(), MofNCompleteColumn(),
            TimeElapsedColumn(), TimeRemainingColumn()]
    res = []
    with Progress(*cols, console=con) as prog:
        task = prog.add_task("build", total=len(cells))
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(one_cell)(r, Path(shards), tifs[r["cell_id"]], setting) for r in cells.to_dict("records"))
        for r in gen:
            res.append(r)
            prog.advance(task)
    keep = [r is not None for r in res]
    graphs = [r[0] for r in res if r is not None]
    names = next(r[1] for r in res if r is not None)
    cells = cells[keep].reset_index(drop=True)

    torch.save(graphs, out / "graphs.pt")
    cells[["cell_id", "stage", "y", "fov_id", "V_cell_um3"]].to_csv(out / "cells.csv", index=False)
    cells.to_csv(out / "heuristic.csv", index=False)
    (out / "feature_names.json").write_text(json.dumps(names, indent=0))
    n = np.array([g.num_nodes for g in graphs])
    (out / "build.json").write_text(json.dumps({"params": params, "n_cells": len(graphs), "dropped_empty": int(len(keep) - sum(keep)),
                                                "nodes_median": int(np.median(n)), "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
    con.print(f"[green]wrote {out}[/]  {len(graphs)} graphs, nodes median {int(np.median(n))} "
              f"(range {n.min()}-{n.max()}), {len(names)} node features + 3 coords")
    return out


def _per_stage_arg(values):
    """--per-stage 30  |  --per-stage M0=1500 M1M2=200  (unlisted stages: all cells)"""
    if not values:
        return None
    if len(values) == 1 and "=" not in values[0]:
        return int(values[0])
    return {k: (None if v.lower() in ("all", "none") else int(v)) for k, v in (x.split("=") for x in values)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--per-stage", nargs="*", default=None, help="cap per stage: N, or STAGE=N ... (default all)")
    ap.add_argument("--max-per-fov", type=int, default=None)
    ap.add_argument("--setting", default=R0_SETTING)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--shards", default=str(ROOT / "outputs/sweep/shards"))
    ap.add_argument("--force", action="store_true", help="rebuild even if the dataset exists")
    a = ap.parse_args(argv)
    build(a.name, _per_stage_arg(a.per_stage), a.max_per_fov, a.setting, a.seed, a.n_jobs, a.shards, a.force)


if __name__ == "__main__":
    main()
