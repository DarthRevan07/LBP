"""Frozen train / val / test split, stored next to the dataset so every model sees the same cells.

splits.json holds cell ids per split, the settings that made it, a hash of the dataset's cell list, and the
per-stage counts. make_frozen_split() refuses to overwrite an existing split unless force=True, and
load_split() refuses a split made for a different cell list, so a run can never silently re-split.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mitonet.graphs import STAGES

from .runtime import fov_split


def _hash(cell_ids) -> str:
    return hashlib.sha1(",".join(map(str, sorted(int(c) for c in cell_ids))).encode()).hexdigest()[:16]


def make_frozen_split(dataset_dir: str | Path, val: float = 0.15, test: float = 0.15, seed: int = 0,
                      force: bool = False) -> tuple[Path, dict, bool]:
    """Write <dataset>/splits.json (whole FOVs per split, stratified by stage). Returns (path, split, created)."""
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / "splits.json"
    cells = pd.read_csv(dataset_dir / "cells.csv")
    if path.exists() and not force:
        split = json.loads(path.read_text())
        if split["cells_hash"] != _hash(cells.cell_id):
            raise RuntimeError(f"{path} was made for a different cell list; delete it or pass force=True")
        return path, split, False
    idx = fov_split(cells.y.to_numpy(), cells.fov_id.to_numpy(), val, test, seed)
    split = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "params": {"val": val, "test": test, "seed": seed},
             "cells_hash": _hash(cells.cell_id), "n_cells": len(cells),
             **{k: sorted(int(c) for c in cells.cell_id.iloc[v]) for k, v in idx.items()}}
    split["counts"] = counts(cells, split)
    path.write_text(json.dumps(split, indent=1))
    return path, split, True


def counts(cells: pd.DataFrame, split: dict) -> dict:
    out = {}
    for k in ("train", "val", "test"):
        st = cells.set_index("cell_id").loc[split[k], "stage"].value_counts()
        out[k] = {s: int(st.get(s, 0)) for s in STAGES}
    return out


def load_split(path: str | Path, cell_ids) -> dict[str, np.ndarray]:
    """Indices into `cell_ids` for train / val / test from a frozen split file."""
    split = json.loads(Path(path).read_text())
    cell_ids = np.asarray([int(c) for c in cell_ids])
    if split["cells_hash"] != _hash(cell_ids):
        raise RuntimeError(f"{path} does not match this dataset's cells (different hash); rebuild the split")
    pos = {c: i for i, c in enumerate(cell_ids)}
    return {k: np.array([pos[c] for c in split[k]]) for k in ("train", "val", "test")}


def resolve_split(cfg: dict, root: Path, cell_ids, y, fov) -> tuple[dict[str, np.ndarray], str]:
    """cfg.data.split_file: a path, "auto" (= <dataset>/splits.json) or null (fresh split from cfg.data.split)."""
    sf = cfg["data"].get("split_file")
    if sf:
        p = root / cfg["data"]["dataset"] / "splits.json" if sf == "auto" else Path(sf)
        p = p if p.is_absolute() else root / p
        return load_split(p, cell_ids), str(p)
    s = cfg["data"]["split"]
    return fov_split(np.asarray(y), np.asarray(fov), s["val"], s["test"], cfg["run"]["seed"]), "fresh (not frozen)"
