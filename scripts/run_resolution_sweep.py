"""Resolution sweep: cells x settings -> parquet tables (docs/SPEC_resolution_sweep.md, sections 1, 4, 5).

    .lbp/bin/python scripts/run_resolution_sweep.py --time-one        # step 4: time one cell, choose the mode
    .lbp/bin/python scripts/run_resolution_sweep.py                    # run in the mode from run_meta.json
    .lbp/bin/python scripts/run_resolution_sweep.py --merge            # concatenate shards into the tables

Each worker loads a cell once and runs every (k, s, channel) field in memory; the cheap steps (tau,
conn, min_psf) reuse the field. Output is one shard per cell under outputs/sweep/shards/, so the run is
resumable: a cell whose shard already holds all its settings is skipped. --cache additionally writes the
fields as float16 .npy (about 13 MB per field; only sensible for small reruns).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from mitonet import components as cp  # noqa: E402
from mitonet import degrade as dg  # noqa: E402
from mitonet.io import load_allen_crop_seg  # noqa: E402
from mitonet.matching import build_match_sets  # noqa: E402

STAGES = ["M0", "M1M2", "M3", "M4M5", "M6M7_single", "M6M7_complete"]


def load_cfg():
    return yaml.safe_load(open(ROOT / "configs/sweep.yaml"))


def cell_table(cfg) -> pd.DataFrame:
    """Included cells that have a mask on disk, with covariates and paths."""
    c = pd.read_csv(ROOT / cfg["paths"]["cells_csv"])
    c = c[(c.edge_flag == 0) & (c.outlier == "No")].rename(columns={"CellId": "cell_id", "cell_stage": "stage", "FOVId": "fov_id"})
    paths = {int(p.name.split("_")[0]): p for p in (ROOT / cfg["paths"]["downloads"]).glob("*.ome.tif")}
    c = c[c.cell_id.isin(paths)].copy()
    c["path"] = c.cell_id.map(paths).astype(str)
    c["V_cell_um3"] = c.MEM_shape_volume * cfg["voxel_um"] ** 3  # metadata volumes are in voxels
    return c[["cell_id", "stage", "fov_id", "path", "MEM_shape_volume", "STR_shape_volume", "MEM_position_depth", "V_cell_um3"]]


def grid_from_cfg(cfg) -> list[dg.Setting]:
    return dg.settings_grid(cfg["grid"], stress=bool(cfg.get("stress", True)), volpres=bool(cfg.get("volpres", True)))


def _downsample_bool(m: np.ndarray, s: int) -> np.ndarray:
    if s == 1:
        return m
    field, _ = dg.blur_resample(m, 1.0, 1.0, s, fill_holes=False)
    return field >= 0.5


def process_cell(row: dict, settings: list[dg.Setting], out_dir: Path, cache: bool = False) -> float:
    t0 = time.perf_counter()
    vox = dg.VOXEL_UM
    shard = out_dir / "shards" / f"{row['cell_id']}"
    masks, _ = load_allen_crop_seg(row["path"], return_all=True)

    native, _ = dg.degrade_mask(masks["struct"], vox, dg.R0)
    native_vol = {ch: float(dg.ndi.binary_fill_holes(masks[ch]).sum()) * vox ** 3 for ch in ("struct", "struct_roof")}
    comps, cells, lin = [], [], []
    dna_edt: dict[int, np.ndarray | None] = {}
    by_field: dict[tuple, list[dg.Setting]] = {}
    for st in settings:
        by_field.setdefault(st.cache_key, []).append(st)
    for (k, s, ch), group in by_field.items():
        cpath = out_dir / "cache" / f"{row['cell_id']}_k{k:g}_s{s}_{ch}.npy"
        if cache and cpath.exists():
            field = np.load(cpath).astype(np.float32)
        else:
            field, _ = dg.blur_resample(masks[ch], vox, k, s)
            if cache:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                np.save(cpath, field.astype(np.float16))
        vox_out = s * vox
        v0 = native_vol[ch]
        if s not in dna_edt:
            dna = _downsample_bool(masks["dna"], s)[tuple(slice(0, n) for n in field.shape)]
            dna_edt[s] = cp.dna_distance(dna, s * vox)
        for st in group:
            lab = dg.finish(field, vox_out, st, v0)
            ct = cp.component_table(lab, vox_out, dg.psf_volume_um3(st.k), dna_edt=dna_edt[s])
            summ = cp.cell_summary(ct)
            meta = {"cell_id": row["cell_id"], "setting_id": st.setting_id}
            comps.append(ct.assign(**meta))
            cells.append({**meta, "stage": row["stage"], "fov_id": row["fov_id"], "V_cell_um3": row["V_cell_um3"], **summ})
            lin.append(cp.lineage_table(native, lab, s).assign(**meta))
    shard.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(comps).to_parquet(f"{shard}.components.parquet", index=False)
    pd.concat(lin).to_parquet(f"{shard}.lineage.parquet", index=False)
    pd.DataFrame(cells).to_parquet(f"{shard}.cells.parquet", index=False)  # written last: marks the shard complete
    return time.perf_counter() - t0


def graph_settings(grid: list[dg.Setting]) -> list[dg.Setting]:
    """Settings graphs are built for: the k axis (both tau modes) and the stress setting, on every cell."""
    if len(grid) <= 12:  # small grid: graphs for every setting
        return list(grid)
    return [s for s in grid if s.family == "stress" or
            ((s.s, s.conn, s.min_psf, s.channel) == (1, 26, 0.0, "struct") and (s.tau_mode == "vol" or s.tau == 0.5))]


def process_cell_graphs(row: dict, settings: list[dg.Setting], out_dir: Path, gcfg: dict) -> float:
    """Skeleton graphs per setting (cropped to the mask's bounding box), written as graph shards."""
    from scipy import ndimage as ndi

    from mitonet.preprocess import graph_from_mask

    t0 = time.perf_counter()
    vox = dg.VOXEL_UM
    masks, _ = load_allen_crop_seg(row["path"], return_all=True)
    native_vol = {ch: float(ndi.binary_fill_holes(masks[ch]).sum()) * vox ** 3 for ch in ("struct", "struct_roof")}
    fields = {}
    gc, gn, ge = [], [], []
    for st in settings:
        if st.cache_key not in fields:
            fields = {st.cache_key: dg.blur_resample(masks[st.channel], vox, st.k, st.s)}
        field, vox_out = fields[st.cache_key]
        lab = dg.finish(field, vox_out, st, native_vol[st.channel])
        meta = {"cell_id": row["cell_id"], "setting_id": st.setting_id}
        V = float((lab > 0).sum()) * vox_out ** 3
        if lab.max() == 0:
            gc.append(meta)
            continue
        box = ndi.find_objects((lab > 0).astype(np.int8))[0]
        box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)
        g = graph_from_mask(lab[box] > 0, vox_out, gcfg["min_tip_length_um"], gcfg["junction_radius_um"], labels=lab[box])
        g.pos = g.pos + np.array([b.start for b in box]) * vox_out  # back to crop coordinates
        m, nodes, edges = cp.graph_tables(g, V)
        gc.append({**meta, **m})
        gn.append(nodes.assign(**meta))
        ge.append(edges.assign(**meta))
    shard = out_dir / "shards" / f"{row['cell_id']}"
    shard.parent.mkdir(parents=True, exist_ok=True)
    if gn:
        pd.concat(gn).to_parquet(f"{shard}.graph_nodes.parquet", index=False)
        pd.concat(ge).to_parquet(f"{shard}.graph_edges.parquet", index=False)
    pd.DataFrame(gc).to_parquet(f"{shard}.graph_cells.parquet", index=False)  # written last
    return time.perf_counter() - t0


def done_settings(out_dir: Path, cell_id: int, kind: str = "cells") -> set[str]:
    p = out_dir / "shards" / f"{cell_id}.{kind}.parquet"
    return set(pd.read_parquet(p, columns=["setting_id"]).setting_id) if p.exists() else set()


def plan(cfg, cells: pd.DataFrame, matches: pd.DataFrame, mode: str) -> dict[int, list[dg.Setting]]:
    """cell_id -> settings to run. full: every cell x grid. reduced: k axis (others at r0, both tau
    modes) for all cells, full grid for <= N treated cells per stage plus all their match-set controls."""
    grid = grid_from_cfg(cfg)
    if cfg.get("run_cells") == "matched":
        cells = cells[cells.cell_id.isin(set(matches.cell_id) | set(matches.ctrl_id))]
    if mode == "full":
        return {c: grid for c in cells.cell_id}
    k_axis = [s for s in grid if (s.tau, s.s, s.conn, s.min_psf, s.channel) == (0.5, 1, 26, 0.0, "struct")]
    k_axis += [s for s in grid if s.family == "stress"]
    rng = np.random.default_rng(cfg["subsample"]["seed"])
    n = cfg["subsample"]["max_cells_per_stage"]
    trt = matches.drop_duplicates("cell_id")
    sub = set()
    for st, g in trt.groupby("stage"):
        ids = np.sort(g.cell_id.to_numpy())
        sub.update(rng.choice(ids, min(n, ids.size), replace=False).tolist())
    sub.update(matches[matches.cell_id.isin(sub)].ctrl_id.tolist())
    return {c: (grid if c in sub else k_axis) for c in cells.cell_id}


def main(argv=None):
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-one", action="store_true")
    ap.add_argument("--mode", choices=["full", "reduced"], default=None, help="override run_meta.json")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--graphs", action="store_true", help="graph pass: k-axis + stress settings on every cell")
    ap.add_argument("--n-jobs", type=int, default=cfg["n_jobs"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="output dir (default: config paths.out)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / cfg["paths"]["out"]
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    if a.merge:
        for kind in ["cells", "components", "lineage", "graph_cells", "graph_nodes", "graph_edges"]:
            files = sorted((out / "shards").glob(f"*.{kind}.parquet"))
            if not files:
                continue
            pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(out / f"{kind}.parquet", index=False)
            print(kind, len(files), "shards")
        return

    cells = cell_table(cfg)
    cells.groupby("stage").size().reindex(STAGES, fill_value=0).rename("n_cells").to_csv(out / "stage_counts.csv")
    mcfg = cfg["matching"]
    matches = build_match_sets(cells, var=mcfg["variable"], tol=mcfg["tol"], min_matches=mcfg["min_matches"],
                               max_controls=mcfg["max_controls"], seed=cfg["bootstrap"]["seed"])
    matches.to_parquet(out / "match_sets.parquet", index=False)
    print(cells.stage.value_counts().reindex(STAGES).to_dict(), "| matched treated:", matches.cell_id.nunique())

    grid = grid_from_cfg(cfg)
    if a.time_one:
        row = cells[cells.cell_id == 231131].iloc[0].to_dict() if (cells.cell_id == 231131).any() else cells.iloc[0].to_dict()
        sec = process_cell(row, grid, out / "timing", a.cache)
        per_cell = sec / a.n_jobs
        proj_h = per_cell * len(cells) / 3600
        mode = "full" if proj_h <= cfg["subsample"]["budget_hours"] else "reduced"
        meta.update({"timing_cell": int(row["cell_id"]), "timing_s_full_grid": round(sec, 1), "n_settings": len(grid),
                     "n_cells": int(len(cells)), "n_jobs": a.n_jobs, "projected_full_h": round(proj_h, 2), "mode": mode,
                     "matching": mcfg, "summary": cfg["summary"]})
        meta_path.write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
        return

    if a.graphs:
        gs = graph_settings(grid)
        rows = cells.set_index("cell_id")
        run_ids = set(plan(cfg, cells, matches, "full"))
        jobs = [(rows.loc[c].to_dict() | {"cell_id": c}) for c in cells.cell_id
                if c in run_ids and {s.setting_id for s in gs} - done_settings(out, c, "graph_cells")]
        if a.limit:
            jobs = jobs[: a.limit]
        print(f"graphs: {len(jobs)} cells x {len(gs)} settings")
        t0 = time.time()
        Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(process_cell_graphs)(r, gs, out, cfg["graphs"]) for r in jobs)
        meta.update({"graph_settings": [s.setting_id for s in gs], "graph_hours": round((time.time() - t0) / 3600, 2)})
        meta_path.write_text(json.dumps(meta, indent=2))
        return

    mode = a.mode or meta.get("mode")
    if mode is None:
        raise SystemExit("run --time-one first (or pass --mode)")
    todo_plan = plan(cfg, cells, matches, mode)
    rows = cells.set_index("cell_id")
    jobs = []
    for cid, sts in todo_plan.items():
        missing = {s.setting_id for s in sts} - done_settings(out, cid)
        if missing:
            jobs.append((rows.loc[cid].to_dict() | {"cell_id": cid}, sts))
    if a.limit:
        jobs = jobs[: a.limit]
    meta.update({"mode_ran": mode, "n_cells_planned": len(todo_plan),
                 "n_cells_full_grid": sum(len(v) == len(grid) for v in todo_plan.values())})
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"mode={mode}: {len(jobs)} cells to run")
    t0 = time.time()
    Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(process_cell)(r, s, out, a.cache) for r, s in jobs)
    print(f"done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
