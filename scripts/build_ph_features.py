"""Vietoris-Rips persistent homology features for cell skeletons (mitochondria only), from the labelled graph dataset.

Per cell: H0/H1 diagrams of the densified 3D skeleton, summary statistics and Betti curves (mitonet.topo.ph), both in
um ("ph_") and after scaling the points by the skeleton's RMS radius ("phn_", size-free).

    .lbp/bin/python scripts/build_ph_features.py --per-stage 10            # representative cells (pilot)
    .lbp/bin/python scripts/build_ph_features.py --all --name full         # every cell of the dataset
Writes outputs/learn/ph/<name>/{features.csv, diagrams.npz, build.json}.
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
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.topo.ph import cell_features  # noqa: E402


def one(cell_id, y, fov, pos, ei, a):
    out = {"cell_id": cell_id, "stage": STAGES[y], "y": y, "fov_id": fov}
    dg = {}
    for tag, norm in (("ph", False), ("phn", True)):
        d, v, names, npts, scale = cell_features(pos, ei, a.step, a.max_edge if not norm else a.max_edge_norm, a.h1_grid, norm)
        out.update({f"{tag}_{n}": x for n, x in zip(names, v)})
        out[f"{tag}_n_points"], out[f"{tag}_scale"] = npts, scale
        dg[tag] = d
    return out, dg


def main(argv=None):
    import torch
    from joblib import Parallel, delayed
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="outputs/learn/datasets/full")
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--per-stage", type=int, default=10)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--step", type=float, default=0.5, help="um between points along a branch")
    ap.add_argument("--max-edge", type=float, default=4.0, help="largest Rips radius, um")
    ap.add_argument("--max-edge-norm", type=float, default=0.35, help="largest radius after size normalisation (units of RMS radius; ~3 um)")
    ap.add_argument("--h1-grid", type=float, default=0.75, help="voxel size of the H1 subsample, um")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args(argv)

    G = torch.load(ROOT / a.dataset / "graphs.pt", weights_only=False)
    y = np.array([int(g.y) for g in G])
    if a.all:
        idx = np.arange(len(G))
    else:
        rng = np.random.default_rng(0)
        idx = np.concatenate([rng.choice(np.flatnonzero(y == s), min(a.per_stage, (y == s).sum()), replace=False) for s in range(len(STAGES))])
    out = ROOT / "outputs/learn/ph" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = []
    cols = [SpinnerColumn("dots"), TextColumn("[bold]Rips persistence"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn()]
    with Progress(*cols) as prog:
        task = prog.add_task("ph", total=len(idx))
        gen = Parallel(n_jobs=a.n_jobs, return_as="generator")(
            delayed(one)(G[i].cell_id, int(G[i].y), G[i].fov_id, G[i].pos.numpy(), G[i].edge_index.numpy(), a) for i in idx)
        for r in gen:
            res.append(r)
            prog.advance(task)
    df = pd.DataFrame([r[0] for r in res])
    df.to_csv(out / "features.csv", index=False)
    np.savez_compressed(out / "diagrams.npz", **{f"{r[0]['cell_id']}_{tag}_H{k}": d for r in res for tag, dg in r[1].items() for k, d in dg.items()})
    (out / "build.json").write_text(json.dumps({**vars(a), "n_cells": len(df), "minutes": round((time.time() - t0) / 60, 2)}, indent=1))
    print(f"wrote {out}: {len(df)} cells, {sum(c.startswith('ph_') for c in df.columns)} + {sum(c.startswith('phn_') for c in df.columns)} features, {(time.time() - t0) / 60:.1f} min")
    show = ["ph_H0_n_life_gt0.5", "ph_H0_max", "ph_H0_q90", "ph_H1_total", "ph_H1_n_life_gt0.5", "phn_H0_q90", "phn_H1_total"]
    print(df.groupby("stage", sort=False)[show].median().round(2).to_string())


if __name__ == "__main__":
    main()
