"""Perturbation figure + table rows for the paper, from scripts/perturb_eval.py output.

    .lbp/bin/python report/mito_exploration/make_perturb_figure.py
Writes fig_perturb.pdf and tab_perturb.tex next to this file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUMMARY = ROOT / "runs/perturb/20261129-194216/summary.csv"
CHANCE = 1 / 6

MODELS = {  # key: (label, colour, line style)
    "gcn/mito": ("GCN · mito", "#4c72b0", ":"),
    "gcn/mito_arr": ("GCN · mito + layout", "#4c72b0", "--"),
    "gcn/full": ("GCN · full", "#4c72b0", "-"),
    "gat/mito": ("GAT · mito", "#c44e52", ":"),
    "gat/mito_arr": ("GAT · mito + layout", "#c44e52", "--"),
    "gat/full": ("GAT · full", "#c44e52", "-"),
}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.3,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})


def main():
    s = pd.read_csv(SUMMARY)
    clean = s[s.perturbation == "none"].set_index("model").bacc

    def retained(row):
        return (row.bacc - CHANCE) / (clean[row.model] - CHANCE)

    s["retained"] = s.apply(retained, axis=1)
    s["retained_sd"] = s.bacc_sd.fillna(0) / s.model.map(clean - CHANCE)

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.05), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1, 1, 1.25]})
    panels = [("mask", [0, 0.15, 0.25, 0.5, 0.75, 1.0], "node inputs masked", "Masking: what is a node?"),
              ("tips", [0, 0.1, 0.2, 0.3], "nodes removed (tips)", "Tip removal: lost twigs"),
              ("drop", [0, 0.1, 0.2, 0.3], "nodes removed (any)", "Random removal: cuts")]
    for ax, (kind, xs, xl, title) in zip(axes, panels):
        for m, (lab, col, ls) in MODELS.items():
            d = s[(s.model == m) & (s.perturbation == kind)].sort_values("level")
            y = np.r_[1.0, d.retained.to_numpy()]
            e = np.r_[0.0, d.retained_sd.to_numpy()]
            ax.plot(xs, y, color=col, ls=ls, lw=1.1, marker="o", ms=2.2, label=lab)
            ax.fill_between(xs, y - e, y + e, color=col, alpha=0.08, lw=0)
        ax.axhline(0, color="black", lw=0.5)
        ax.axhline(1, color="grey", lw=0.4, ls="--")
        ax.set_xlabel(xl)
        ax.set_title(title)
        ax.set_ylim(-0.15, 1.15)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("share of above-chance\naccuracy retained")

    # structure-destroying controls as grouped bars
    ax = axes[3]
    ctrls = [("shuffle_features", "inputs\nshuffled"), ("no_edges", "no\nedges")]
    w = 0.13
    for i, (m, (lab, col, ls)) in enumerate(MODELS.items()):
        vals = [float(s[(s.model == m) & (s.perturbation == c)].retained.iloc[0]) for c, _ in ctrls]
        hatch = {":": "....", "--": "////", "-": None}[ls]
        ax.bar(np.arange(2) + (i - 2.5) * w, vals, w, color=col if ls == "-" else "white", edgecolor=col, hatch=hatch, lw=0.7)
    ax.set_xticks(range(2), [l for _, l in ctrls])
    ax.axhline(0, color="black", lw=0.5)
    ax.axhline(1, color="grey", lw=0.4, ls="--")
    ax.set_ylim(-0.15, 1.15)
    ax.set_title("Structure scrambled")
    ax.grid(alpha=0.25, lw=0.4, axis="y")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(HERE / "fig_perturb.pdf")
    plt.close(fig)

    # table rows: absolute balanced accuracy
    rows_def = [("none", 0.0, "clean"), ("mask", 0.25, "mask 25\\%"), ("mask", 0.5, "mask 50\\%"), ("mask", 1.0, "mask 100\\%"),
                ("tips", 0.3, "remove 30\\% (tips)"), ("drop", 0.1, "remove 10\\% (any)"), ("drop", 0.3, "remove 30\\% (any)"),
                ("shuffle_features", 0.0, "shuffle inputs"), ("no_edges", 0.0, "no edges")]
    lines = []
    for kind, lev, lab in rows_def:
        cells = []
        vals = [float(s[(s.model == m) & (s.perturbation == kind) & np.isclose(s.level, lev)].bacc.iloc[0]) for m in MODELS]
        top = f"{max(vals):.2f}"
        for v in vals:
            txt = f"{v:.2f}"
            if txt == top:
                txt = f"\\textbf{{{txt}}}"
            cells.append(f"\\textit{{{txt}}}" if v < CHANCE + 0.04 and kind != "none" else txt)
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if kind == "none":
            lines.append("\\midrule")
    (HERE / "tab_perturb.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
