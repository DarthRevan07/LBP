"""Volume-matched stage effects with an FOV cluster bootstrap (docs/SPEC_resolution_sweep.md, section 6).

Match sets are built once, independent of the setting r. For each non-M0 cell i, M(i) is a seeded random
draw of at most `max_controls` M0 cells (with masks) from the window |V_j - V_i| / V_i <= tol; i is kept only
if the window holds >= min_matches cells. The draw caps the bootstrap cost (B x settings x cells x |M|).

    rho_i(r) = x_i(r) / median_{j in M(i)} x_j(r)
    theta_S(r) = summary_i rho_i(r):  "median" -> exp(median log rho) (the report's summary)
                                      "geomean" -> exp(mean log rho)   (the spec's)

Bootstrap replicates are integer count vectors over cells (multiplicities). Weighted medians use those
counts, and controls with count 0 are excluded, so M(i) is restricted to resampled M0 cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_match_sets(cells: pd.DataFrame, var: str = "MEM_shape_volume", tol: float = 0.05,
                     min_matches: int = 10, max_controls: int = 30, seed: int = 0) -> pd.DataFrame:
    """cells: columns cell_id, stage, `var`. Rows with stage M0 are controls.

    Returns long table (cell_id, stage, ctrl_id, n_window) with one row per (treated cell, drawn control).
    """
    ctrl = cells[cells.stage == "M0"].sort_values("cell_id")
    trt = cells[cells.stage != "M0"].sort_values("cell_id")
    v, cid = ctrl[var].to_numpy(float), ctrl.cell_id.to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for i, st, x in zip(trt.cell_id, trt.stage, trt[var].to_numpy(float)):
        idx = np.flatnonzero(np.abs(v - x) / x <= tol)
        if idx.size < min_matches:
            continue
        pick = rng.choice(idx, min(max_controls, idx.size), replace=False)
        rows += [(i, st, c, idx.size) for c in cid[np.sort(pick)]]
    return pd.DataFrame(rows, columns=["cell_id", "stage", "ctrl_id", "n_window"])


def _weighted_median(vals: np.ndarray, w: np.ndarray, axis: int = -1) -> np.ndarray:
    """Weighted lower median along `axis`; vals sorted along axis already, w >= 0 broadcastable. NaN if sum w = 0."""
    cw = np.cumsum(w, axis=axis)
    tot = np.take(cw, [-1], axis=axis)
    k = np.argmax(cw >= tot / 2.0, axis=axis)
    out = np.take_along_axis(np.broadcast_to(vals, cw.shape), np.expand_dims(k, axis), axis).squeeze(axis)
    return np.where(np.squeeze(tot, axis) > 0, out, np.nan)


class MatchedDesign:
    """Precomputed index arrays for fast theta over many (setting, replicate) pairs."""

    def __init__(self, cell_ids: np.ndarray, matches: pd.DataFrame):
        self.cell_ids = np.asarray(cell_ids)
        pos = pd.Series(np.arange(len(self.cell_ids)), index=self.cell_ids)
        m = matches[matches.cell_id.isin(pos.index) & matches.ctrl_id.isin(pos.index)]
        self.stages = sorted(m.stage.unique())
        self.groups = {}
        for st in self.stages:
            ms = m[m.stage == st]
            trt = ms.cell_id.unique()
            K = ms.groupby("cell_id").size().max()
            C = np.full((len(trt), K), -1, int)
            for r, (i, g) in enumerate(ms.groupby("cell_id", sort=False)):
                C[r, :len(g)] = pos[g.ctrl_id].to_numpy()
            order = pd.Index(ms.cell_id.drop_duplicates())
            self.groups[st] = (pos[order].to_numpy(), C)

    def theta(self, x: np.ndarray, counts: np.ndarray | None = None, summary: str = "median") -> dict[str, np.ndarray]:
        """x: (n_cells,) metric per cell (aligned with cell_ids). counts: (B, n_cells) multiplicities or None.

        Returns {stage: theta} with theta of shape (B,) (or scalar if counts is None).
        """
        single = counts is None
        cnt = np.ones((1, len(x))) if single else np.asarray(counts, float)
        out = {}
        for st, (ti, C) in self.groups.items():
            valid = C >= 0
            Cc = np.where(valid, C, 0)
            xc = np.where(valid, x[Cc], np.inf)  # (T, K)
            order = np.argsort(xc, axis=1)
            xs = np.take_along_axis(xc, order, 1)
            Cs = np.take_along_axis(Cc, order, 1)
            vs = np.take_along_axis(valid, order, 1)
            w = cnt[:, Cs] * vs  # (B, T, K)
            med = _weighted_median(xs[None], w, axis=-1)  # (B, T)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(x[ti][None] / med)
            wt = cnt[:, ti] * np.isfinite(lr)
            lr = np.where(np.isfinite(lr), lr, 0.0)
            if summary == "geomean":
                th = np.exp((wt * lr).sum(1) / wt.sum(1))
            elif summary == "median":
                o = np.argsort(lr, axis=1)
                th = np.exp(_weighted_median(np.take_along_axis(lr, o, 1), np.take_along_axis(wt, o, 1)))
            else:
                raise ValueError(summary)
            out[st] = th[0] if single else th
        return out


def stage_effect(x: pd.Series, matches: pd.DataFrame, summary: str = "median") -> dict[str, float]:
    """theta_S for one setting: x is a metric indexed by cell_id."""
    d = MatchedDesign(x.index.to_numpy(), matches)
    return {k: float(v) for k, v in d.theta(x.to_numpy(float), summary=summary).items()}


def cluster_bootstrap(fov_ids: np.ndarray, B: int = 2000, seed: int = 0, return_fovs: bool = False):
    """Two-stage cluster bootstrap: resample FOVs with replacement, then cells within each sampled FOV.

    fov_ids: (n_cells,) FOV of each cell. Returns counts (B, n_cells) int32, and if return_fovs the
    (B, n_fov) array of sampled FOV ids per replicate.
    """
    fov_ids = np.asarray(fov_ids)
    fovs, inv = np.unique(fov_ids, return_inverse=True)
    members = [np.flatnonzero(inv == f) for f in range(len(fovs))]
    rng = np.random.default_rng(seed)
    counts = np.zeros((B, len(fov_ids)), np.int32)
    drawn = np.empty((B, len(fovs)), fovs.dtype)
    for b in range(B):
        pick = rng.integers(0, len(fovs), len(fovs))
        drawn[b] = fovs[pick]
        cells = np.concatenate([members[f][rng.integers(0, members[f].size, members[f].size)] for f in pick])
        np.add.at(counts[b], cells, 1)
    return (counts, drawn) if return_fovs else counts


def percentile_ci(t: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    t = t[np.isfinite(t)]
    a = (1 - level) / 2 * 100
    return float(np.percentile(t, a)), float(np.percentile(t, 100 - a))
