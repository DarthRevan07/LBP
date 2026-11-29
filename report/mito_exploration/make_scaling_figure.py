"""Figure 2 of the exploration report: component count vs mitochondrial volume, and the volume-matched stage effect.

Input : tomm20_cells.csv (exported from data/allen/manifest.csv, TOMM20 rows only)
Output: fig_scaling.pdf + printed numbers used in the text.
Run   : python report/mito_exploration/make_scaling_figure.py

Uses the Allen manifest columns STR_connectivity_cc (number of connected pieces of the
mitochondria mask) and STR_shape_volume (voxels). Our own 26-connected counts agree with
STR_connectivity_cc at the level of stage medians (e.g. M0: 44 vs 45).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VOX_UM3 = 0.108333**3
STAGES = ["M1M2", "M3", "M4M5", "M6M7_single"]
LABEL = {"M1M2": "prophase", "M3": "early prometa.", "M4M5": "prometa./meta.", "M6M7_single": "ana./telo. (1 daughter)"}
COLOR = {"M1M2": "#d1495b", "M3": "#edae49", "M4M5": "#00798c", "M6M7_single": "#66a182"}
MATCH_TOL = 0.05  # +-5% mitochondrial volume
MIN_MATCHES = 10
rng = np.random.default_rng(0)

df = pd.read_csv(HERE / "tomm20_cells.csv")
df["V"] = df.STR_shape_volume * VOX_UM3
df["n"] = df.STR_connectivity_cc
m0 = df[(df.cell_stage == "M0") & (df.outlier == "No") & (df.edge_flag == 0)]
mit = df[(df.downloaded == 1) & df.cell_stage.isin(STAGES)]

# within-interphase scaling: log n = a log V + b
a, b = np.polyfit(np.log(m0.V), np.log(m0.n), 1)
r = np.corrcoef(np.log(m0.V), np.log(m0.n))[0, 1]
print(f"M0 (n={len(m0)}): log n = {a:.3f} log V + {b:.3f}, r = {r:.3f}")

# volume-matched log-ratio per mitotic cell
m0v, m0n = m0.V.to_numpy(), m0.n.to_numpy()
rows = []
for s in STAGES:
    d = []
    for n, v in mit.loc[mit.cell_stage == s, ["n", "V"]].to_numpy():
        idx = np.flatnonzero(np.abs(m0v - v) <= MATCH_TOL * v)
        if len(idx) >= MIN_MATCHES:
            d.append(np.log(n) - np.log(np.median(m0n[idx])))
    d = np.asarray(d)
    boot = [np.median(rng.choice(d, len(d))) for _ in range(2000)]
    lo, hi = np.exp(np.percentile(boot, [2.5, 97.5]))
    rows.append((s, len(d), (mit.cell_stage == s).sum(), np.exp(np.median(d)), lo, hi))
    print(f"{s:12s} matched {len(d)}/{(mit.cell_stage == s).sum()}: x{np.exp(np.median(d)):.2f} [{lo:.2f}, {hi:.2f}]")

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})

hb = ax1.hexbin(m0.V, m0.n, xscale="log", yscale="log", gridsize=40, cmap="Greys", mincnt=1, bins="log", linewidths=0)
for s in STAGES:
    sub = mit[mit.cell_stage == s]
    ax1.scatter(sub.V, sub.n, s=4, alpha=0.55, color=COLOR[s], label=LABEL[s], linewidths=0)
xs = np.geomspace(60, 650, 50)
ax1.plot(xs, np.exp(b) * xs**a, color="k", lw=1.0, ls="--", label=rf"M0 fit: $n\propto V^{{{a:.2f}}}$")
ax1.plot(xs, xs * np.median(m0.n / m0.V), color="k", lw=0.8, ls=":", label=r"linear: $n\propto V$")
ax1.set_xlim(40, 800)
ax1.set_ylim(8, 260)
from matplotlib.ticker import NullFormatter
ax1.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"])
ax1.set_yticks([10, 30, 100], ["10", "30", "100"])
ax1.xaxis.set_minor_formatter(NullFormatter()); ax1.yaxis.set_minor_formatter(NullFormatter())
ax1.set_xlabel(r"mitochondrial volume $V$ per cell ($\mu$m$^3$)")
ax1.set_ylabel("connected components $n$")
ax1.legend(frameon=False, fontsize=6, loc="upper left", markerscale=2)
ax1.set_title(f"(a) interphase cells (grey, n={len(m0):,}) and mitotic cells", fontsize=8)

y = np.arange(len(rows))[::-1]
for yi, (s, k, tot, med, lo, hi) in zip(y, rows):
    ax2.errorbar(med, yi, xerr=[[med - lo], [hi - med]], fmt="o", color=COLOR[s], ms=4, capsize=2)
    ax2.text(1.33, yi, f"{k}/{tot}", va="center", fontsize=6, color="0.4")
ax2.axvline(1, color="k", lw=0.8)
ax2.set_yticks(y, [LABEL[s] for s, *_ in rows])
ax2.set_xlim(0.85, 1.38)
ax2.set_xlabel(r"$n$ relative to interphase cells of equal $V$ ($\pm5\%$)")
ax2.set_title("(b) volume-matched effect, 95% CI", fontsize=8)
ax2.tick_params(axis="y", labelsize=7)

fig.tight_layout()
fig.savefig(HERE / "fig_scaling.pdf")
print("wrote", HERE / "fig_scaling.pdf")
