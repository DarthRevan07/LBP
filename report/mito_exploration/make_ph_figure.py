"""Paper figure: a Vietoris-Rips complex built on one cell's mitochondrial skeleton, its persistence diagram, and
Betti-1 curves by stage for the pilot cells.

    .lbp/bin/python report/mito_exploration/make_ph_figure.py [--cell <cell_id>]
Writes fig_ph.pdf next to this file.
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import LineCollection, PolyCollection
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.topo.ph import cell_features, grid_subsample, skeleton_points  # noqa: E402

SHORT = {"M0": "M0", "M1M2": "M1–2", "M3": "M3", "M4M5": "M4–5", "M6M7_single": "M6–7s", "M6M7_complete": "M6–7c"}
COL = dict(zip(STAGES, ["#7f7f7f", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]))
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})


def complex_at(ax, q, r, skel_xy, title):
    """Rips complex at radius r on points q (projected to y-x): edges and filled triangles."""
    xy = q[:, [2, 1]]
    pairs = np.array(sorted(cKDTree(q).query_pairs(r)))
    ax.plot(*skel_xy.T, ",", color="0.8")
    if len(pairs):
        adj = {}
        for i, j in pairs:
            adj.setdefault(i, set()).add(j)
        tris = [(i, j, k) for i, js in adj.items() for j, k in combinations(sorted(js), 2) if k in adj.get(j, ())]
        if tris:
            ax.add_collection(PolyCollection([xy[list(t)] for t in tris], facecolor="#4c72b0", alpha=0.12, lw=0))
        ax.add_collection(LineCollection([xy[[i, j]] for i, j in pairs], color="#4c72b0", lw=0.35, alpha=0.8))
    ax.scatter(*xy.T, s=1.2, color="black", zorder=3, linewidths=0)
    ax.set_title(title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=None)
    ap.add_argument("--pilot", default=str(ROOT / "outputs/learn/ph/pilot/features.csv"))
    a = ap.parse_args()
    G = torch.load(ROOT / "outputs/learn/datasets/full/graphs.pt", weights_only=False)
    feats = pd.read_csv(a.pilot)
    if a.cell is None:  # a mid-sized interphase cell from the pilot
        m0 = feats[feats.stage == "M0"]
        a.cell = int(m0.iloc[(m0["ph_n_points"] - m0["ph_n_points"].median()).abs().argsort().iloc[0]].cell_id)
    g = next(g for g in G if g.cell_id == a.cell)
    pos, ei = g.pos.numpy(), g.edge_index.numpy()
    pts = skeleton_points(pos, ei)
    q = grid_subsample(pts, 0.75)
    dg, *_ = cell_features(pos, ei)
    skel_xy = pts[:, [2, 1]]

    fig = plt.figure(figsize=(7.0, 2.45), constrained_layout=True)
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.95, 1.05])
    axs = [fig.add_subplot(gs[i]) for i in range(5)]
    sc = axs[0].scatter(*skel_xy.T, c=pts[:, 0], s=0.6, cmap="viridis", linewidths=0)
    axs[0].set_title("(a) skeleton points")
    cb = fig.colorbar(sc, ax=axs[0], orientation="horizontal", shrink=0.8, pad=0.02, aspect=25)
    cb.set_label("height z (µm)", fontsize=6)
    complex_at(axs[1], q, 1.0, skel_xy, "(b) Rips, r = 1 µm")
    complex_at(axs[2], q, 2.0, skel_xy, "(c) r = 2 µm")
    lim = (skel_xy.min(0) - 1, skel_xy.max(0) + 1)
    for ax in axs[:3]:
        ax.set_xlim(lim[0][0], lim[1][0])
        ax.set_ylim(lim[0][1], lim[1][1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    s = 2.0  # scale bar 5 um
    x0, y0 = lim[0][0] + s, lim[0][1] + s
    axs[0].plot([x0, x0 + 5], [y0, y0], color="black", lw=1.2)
    axs[0].text(x0 + 2.5, y0 + 0.8, "5 µm", ha="center", fontsize=6)

    ax = axs[3]
    for k, c, mk in ((0, "#4c72b0", "o"), (1, "#c44e52", "^")):
        d = dg[k]
        fin = d[np.isfinite(d[:, 1])]
        ax.scatter(fin[:, 0], fin[:, 1], s=4, color=c, marker=mk, alpha=0.6, linewidths=0, label=f"H{k} ({len(fin)})")
    m = 4.2
    ax.plot([0, m], [0, m], color="black", lw=0.5)
    ax.axhline(0.5, color="0.6", lw=0.4, ls=":")
    ax.set_xlim(-0.1, m)
    ax.set_ylim(-0.1, m)
    ax.set_xlabel("birth radius (µm)")
    ax.set_ylabel("death radius (µm)")
    ax.set_title("(d) persistence")
    ax.legend(frameon=False, loc="lower right")

    ax = axs[4]
    cols = [c for c in feats.columns if c.startswith("ph_H1_betti_r")]
    radii = [float(c.split("_r")[-1]) for c in cols]
    for st in STAGES:
        d = feats[feats.stage == st][cols]
        ax.plot(radii, d.median(0), color=COL[st], lw=1.1, label=SHORT[st])
    ax.set_xlabel("radius r (µm)")
    ax.set_ylabel("loops alive (median)")
    ax.set_title("(e) Betti-1 by stage")
    ax.legend(frameon=False, ncol=1, fontsize=5.5, loc="upper right", handlelength=1.2)
    fig.savefig(HERE / "fig_ph.pdf")
    print(f"cell {a.cell} ({STAGES[int(g.y)]}): {len(pts)} points, H0 {len(dg[0])}, H1 {len(dg[1])} bars -> fig_ph.pdf")


if __name__ == "__main__":
    main()
