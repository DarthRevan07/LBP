"""Report figure: one representative cell per stage, mitochondrial surface faded, skeleton graph in bold.

Representative = the cell (with a downloaded mask, edge_flag 0, not an outlier) closest to its stage's median of
log STR_connectivity_cc and log STR_shape_volume, after scaling each by its stage spread. Setting r0
(native resolution, 26-connectivity). Skeleton drawn before spur pruning; nodes after merging and pruning.

    .lbp/bin/python scripts/make_stage_graph_figure.py --out report/mito_exploration/fig_stage_graphs.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mitonet.viz import EDGE, JUNC, SURF, TIP, show_cell  # noqa: E402

STAGES = ["M0", "M1M2", "M3", "M4M5", "M6M7_single", "M6M7_complete"]
NAMES = {"M0": "Interphase (M0)", "M1M2": "Prophase (M1M2)", "M3": "Early prometaphase (M3)",
         "M4M5": "Prometaphase/metaphase (M4M5)", "M6M7_single": "Anaphase/telophase, single (M6M7)",
         "M6M7_complete": "Anaphase/telophase, pair (M6M7)"}
HALF_UM = 18.5       # half-height of every panel in um (parallel projection, same scale everywhere)


def pick_representatives(cfg) -> pd.DataFrame:
    c = pd.read_csv(ROOT / cfg["paths"]["cells_csv"])
    c = c[(c.edge_flag == 0) & (c.outlier == "No")]
    have = {int(p.name.split("_")[0]) for p in (ROOT / cfg["paths"]["downloads"]).glob("*.ome.tif")}
    c = c[c.CellId.isin(have)].copy()
    c["ln"], c["lv"] = np.log(c.STR_connectivity_cc), np.log(c.STR_shape_volume)
    rows = []
    for st in STAGES:
        g = c[c.cell_stage == st]
        z = ((g[["ln", "lv"]] - g[["ln", "lv"]].median()) / g[["ln", "lv"]].std()).pow(2).sum(1)
        rows.append(g.loc[z.idxmin()])
    return pd.DataFrame(rows)


def render(cell_id: int, path: str, size=(1200, 900)):
    """Native resolution, 26-connectivity, fixed scale (HALF_UM): see mitonet.viz.show_cell."""
    return show_cell(cell_id, path=path, size=size, half_um=HALF_UM)


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "report/mito_exploration/fig_stage_graphs.png"))
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES,
                    help="stages to show; 6 -> 2x3 grid, otherwise one row")
    ap.add_argument("--letters", action="store_true",
                    help="label panels (A), (B), ... instead of titles; write the numbers to <out>.csv for a table")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    reps = pick_representatives(cfg).set_index("cell_stage", drop=False).loc[a.stages]
    n = len(reps)
    rows, cols = (2, 3) if n == 6 else (1, n)
    renders = []
    for _, r in reps.iterrows():
        path = next((ROOT / cfg["paths"]["downloads"]).glob(f"{int(r.CellId)}_*.ome.tif"))
        renders.append(render(int(r.CellId), str(path)))
    width_ratios = None
    if a.letters:
        # crop white margins without changing scale: one common vertical window, per-panel horizontal crop,
        # and panel widths proportional to the cropped widths, so 1 px means the same um in every panel
        pad = 15
        boxes = [np.nonzero(img.min(axis=2) < 250) for img, _ in renders]
        y0 = max(min(b[0].min() for b in boxes) - pad, 0)
        y1 = max(b[0].max() for b in boxes) + pad
        renders = [(img[y0:y1, max(b[1].min() - pad, 0):b[1].max() + pad], s) for (img, s), b in zip(renders, boxes)]
        width_ratios = [img.shape[1] for img, _ in renders]
    fig, axes = plt.subplots(rows, cols, figsize=(7.16, 4.6 if rows == 2 else 2.55), squeeze=False,
                             gridspec_kw={"width_ratios": width_ratios} if width_ratios else None)
    table = []
    for i, (ax, (_, r), (img, s)) in enumerate(zip(axes.ravel(), reps.iterrows(), renders)):
        ax.set_axis_off()
        if a.letters:
            ax.imshow(img)
            ax.text(0.0, 1.0, f"({chr(65 + i)})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
            table.append({"panel": chr(65 + i), "stage": r.cell_stage, "cell_id": int(r.CellId), **s})
        else:
            ax.imshow(img)
            ax.set_title(f"{NAMES[r.cell_stage]} · cell {int(r.CellId)}\n{s['n_comp']} comp. · {s['n_junction']} junc. · "
                         f"{s['n_tip']} tips · {s['cycle_rank']} cycles · {s['total_length_um']:.0f} µm", fontsize=6.3, pad=2)
        print(r.cell_stage, int(r.CellId), s["n_comp"], s["n_junction"], s["n_tip"], s["cycle_rank"], round(s["total_length_um"]))
    # 5 um scale bar on the first panel (parallel projection: full render height 900 px = 2 * HALF_UM)
    ax0 = axes.ravel()[0]
    h = ax0.images[0].get_array().shape[0]
    px = 5 / (2 * HALF_UM) * 900
    ax0.plot([30, 30 + px], [h - 40, h - 40], color="#222", lw=2, solid_capstyle="butt")
    ax0.text(30 + px / 2, h - 60, "5 µm", ha="center", va="bottom", fontsize=6)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=EDGE, lw=2.5, label="skeleton"),
               Line2D([], [], marker="o", ls="", color=JUNC, label="junction (degree ≥ 3)"),
               Line2D([], [], marker="o", ls="", color=TIP, label="tip (degree 1)"),
               Line2D([], [], marker="s", ls="", color=SURF, alpha=0.5, label="mitochondrial surface"),
               Line2D([], [], marker="s", ls="", color="#7f8fb8", alpha=0.5, label="nucleus")]
    if a.letters:
        h_in = 1.75  # height of the image row; width follows the summed aspect ratios so nothing is rescaled
        H = renders[0][0].shape[0]
        fig.set_size_inches(sum(width_ratios) / H * h_in + 0.1, h_in + 0.4)
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.2, wspace=0.03)
        pd.DataFrame(table).to_csv(Path(a.out).with_suffix(".csv"), index=False)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
    fig.savefig(a.out, dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
