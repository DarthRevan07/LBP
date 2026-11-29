"""Download the M0 control masks (and missing M6M7_complete cells) for the resolution sweep, in parallel.

Controls: for each included mitotic cell, up to `--per-cell` M0 cells drawn at random (seeded) from its
+-tol cell-volume (MEM_shape_volume) window; the union is downloaded. Resumable: existing files are skipped.

    .lbp/bin/python scripts/download_controls.py --workers 16
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def select_cells(cells: pd.DataFrame, per_cell: int, tol: float, seed: int) -> pd.DataFrame:
    f = cells[(cells.edge_flag == 0) & (cells.outlier == "No")]
    m0, mit = f[f.cell_stage == "M0"], f[f.cell_stage != "M0"]
    rng = np.random.default_rng(seed)
    v = m0.MEM_shape_volume.to_numpy()
    chosen = set()
    for x in mit.sort_values("CellId").MEM_shape_volume:
        idx = np.flatnonzero(np.abs(v - x) / x <= tol)
        chosen.update(m0.CellId.to_numpy()[rng.choice(idx, min(per_cell, idx.size), replace=False)])
    return pd.concat([m0[m0.CellId.isin(chosen)], mit[mit.cell_stage == "M6M7_complete"]])


def main(argv=None):
    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-cell", type=int, default=30)
    ap.add_argument("--limit", type=int, default=None, help="download at most this many (for testing)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cells = pd.read_csv(ROOT / cfg["paths"]["cells_csv"])
    sel = select_cells(cells, a.per_cell, cfg["matching"]["tol"], cfg["bootstrap"]["seed"])
    out = ROOT / cfg["paths"]["downloads"]
    have = {p.name.split("_")[0] for p in out.glob("*.ome.tif")}
    todo = sel[~sel.CellId.astype(str).isin(have)]
    print(f"selected {len(sel)} ({sel.cell_stage.value_counts().to_dict()}); {len(todo)} to download", flush=True)
    (ROOT / cfg["paths"]["out"]).mkdir(parents=True, exist_ok=True)
    sel[["CellId", "cell_stage"]].to_csv(ROOT / cfg["paths"]["out"] / "control_selection.csv", index=False)
    if a.dry_run or todo.empty:
        return
    if a.limit:
        todo = todo.head(a.limit)

    import quilt3
    man = pd.read_csv(ROOT / cfg["paths"]["manifest"], usecols=["CellId", "crop_seg"]).set_index("CellId")["crop_seg"]
    pkg = quilt3.Package.browse("aics/hipsc_single_cell_image_dataset", registry="s3://allencell")

    def fetch(cid):
        key = man[cid]
        dest = out / f"{cid}_{Path(key).name}"
        tmp = dest.with_suffix(".part")
        pkg[key].fetch(str(tmp))
        tmp.rename(dest)  # atomic: a killed run never leaves a truncated .ome.tif
        return cid

    fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, c): c for c in todo.CellId}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except Exception as e:  # keep going; rerun picks up failures
                fails.append(futs[fu])
                print(f"FAIL {futs[fu]}: {e}", file=sys.stderr, flush=True)
            if i % 200 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] failures={len(fails)}", flush=True)
    print(f"done, {len(fails)} failures" + (" (rerun to retry)" if fails else ""))


if __name__ == "__main__":
    main()
