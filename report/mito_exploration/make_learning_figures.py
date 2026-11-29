"""Figures and LaTeX tables for the learning section, read straight from the run directories.

    .lbp/bin/python report/mito_exploration/make_learning_figures.py
Writes fig_learning_curves.pdf, fig_confusion.pdf, tab_learning.tex, tab_per_stage.tex next to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEUR = ROOT / "runs/heuristic/paper_heuristic_20261129-174239"
GCN = ROOT / "runs/gnn/gcn_L2_20261129-165601"
GAT = ROOT / "runs/gnn/full_gat_v2_20261129-170940"
STAGES = ["M0", "M1M2", "M3", "M4M5", "M6M7_single", "M6M7_complete"]
SHORT = ["M0", "M1–2", "M3", "M4–5", "M6–7s", "M6–7c"]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})


def mlp_history(fs="topo"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(HEUR))
    ea.Reload()
    out = {}
    for k in ("balanced_accuracy/train", "balanced_accuracy/val", "loss/train", "loss/val"):
        ev = ea.Scalars(f"mlp/{fs}/{k}")
        out[k] = pd.Series([e.value for e in ev], index=[e.step for e in ev])
    return pd.DataFrame(out).rename_axis("epoch").reset_index()


def errors(path: Path, prefix: str):
    per = pd.read_csv(path / f"{prefix}_per_class.csv")
    cm = pd.read_csv(path / f"{prefix}_confusion.csv", index_col=0).to_numpy()
    return per, cm


def main():
    hm = json.loads((HEUR / "metrics.json").read_text())
    gcn, gat = (json.loads((p / "metrics.json").read_text()) for p in (GCN, GAT))
    curves = {"MLP · descriptors": mlp_history(), "GCN": pd.read_csv(GCN / "history.csv"), "GAT": pd.read_csv(GAT / "history.csv")}
    best = {"MLP · descriptors": next(r for r in hm["results"] if r["model"] == "mlp" and r["features"] == "topo")["val_bacc"],
            "GCN": gcn["best_val_balanced_accuracy"], "GAT": gat["best_val_balanced_accuracy"]}

    # ---- learning curves
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True, constrained_layout=True)
    for ax, (name, h) in zip(axes, curves.items()):
        ax.plot(h.epoch, h["balanced_accuracy/train"], color="#1f77b4", lw=1, label="train")
        ax.plot(h.epoch, h["balanced_accuracy/val"], color="#d62728", lw=1, label="validation")
        e_best = int(h.epoch[h["balanced_accuracy/val"].idxmax()])
        ax.axvline(e_best, color="grey", lw=0.6, ls=":")
        ax.axhline(1 / 6, color="black", lw=0.5, ls="--")
        ax.set_title(f"{name} (best val {best[name]:.2f} @ {e_best})")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("balanced accuracy")
    axes[0].text(2, 1 / 6 + 0.02, "chance", fontsize=6)
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(HERE / "fig_learning_curves.pdf")
    plt.close(fig)

    # ---- confusion matrices (test, row-normalised, counts annotated)
    models = {"Decision tree · descriptors": (HEUR, "tree_topo_test"), "MLP · descriptors": (HEUR, "mlp_topo_test"),
              "GCN": (GCN, "test"), "GAT": (GAT, "test")}
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15), constrained_layout=True)
    for i, (ax, (name, (p, pre))) in enumerate(zip(axes, models.items())):
        _, cm = errors(p, pre)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for r in range(6):
            for c in range(6):
                if cm[r, c]:
                    ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=5.5, color="white" if norm[r, c] > 0.55 else "black")
        ax.set_xticks(range(6), SHORT, rotation=60, ha="right")
        ax.set_yticks(range(6), SHORT if i == 0 else [])
        ax.set_title(name)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true stage")
    fig.colorbar(im, ax=axes, shrink=0.8, label="fraction of true stage")
    fig.savefig(HERE / "fig_confusion.pdf")
    plt.close(fig)

    # ---- summary table
    rows = []
    for r in hm["results"]:
        s = hm["errors"][f"{r['model']}_{r['features']}/test"]["summary"]
        rows.append(("Decision tree" if r["model"] == "tree" else "MLP", "descriptors" if r["features"] == "topo" else "volumes only",
                     r["val_bacc"], s, hm["representation"].get(r["features"], {}).get("knn_purity") if r["model"] == "mlp" else None))
    for name, j in (("GCN", gcn), ("GAT", gat)):
        rows.append((name, "graph", j["best_val_balanced_accuracy"], j["errors"]["test"]["summary"], j["representation"]["knn_purity"]))
    order = {("Decision tree", "volumes only"): 0, ("MLP", "volumes only"): 1, ("Decision tree", "descriptors"): 2, ("MLP", "descriptors"): 3, ("GCN", "graph"): 4, ("GAT", "graph"): 5}
    rows.sort(key=lambda r: order[(r[0], r[1])])
    best_col = {k: max(r[3][k] for r in rows) for k in ("balanced_accuracy", "macro_f1", "weighted_f1", "cohen_kappa", "mcc", "macro_roc_auc")}

    def cell(v, k=None):
        s = f"{v:.2f}"
        return f"\\textbf{{{s}}}" if k and np.isclose(v, best_col[k]) else s

    lines = []
    for m, inp, val, s, knn in rows:
        lines.append(f"{m} & {inp} & {val:.2f} & {cell(s['balanced_accuracy'], 'balanced_accuracy')} & {cell(s['macro_f1'], 'macro_f1')} & "
                     f"{cell(s['weighted_f1'], 'weighted_f1')} & {cell(s['cohen_kappa'], 'cohen_kappa')} & {cell(s['mcc'], 'mcc')} & "
                     f"{cell(s['macro_roc_auc'], 'macro_roc_auc')} & {'--' if knn is None else f'{knn:.2f}'} \\\\")
        if (m, inp) == ("MLP", "volumes only") or (m, inp) == ("MLP", "descriptors"):
            lines.append("\\midrule")
    (HERE / "tab_learning.tex").write_text("\n".join(lines) + "\n")

    # ---- per-stage table: recall / precision / F1 per model
    pl = []
    names = list(models)
    per = {n: errors(*models[n])[0] for n in names}
    for i, st in enumerate(STAGES):
        cells = []
        best = {m: np.nanmax([per[n].iloc[i][m] for n in names]) for m in ("recall", "precision", "f1")}
        for n in names:
            r = per[n].iloc[i]

            def f(v, m):
                if pd.isna(v):
                    return "--"
                return f"\\textbf{{{v:.2f}}}" if f"{v:.2f}" == f"{best[m]:.2f}" else f"{v:.2f}"

            cells.append(f"{f(r.recall, 'recall')} & {f(r.precision, 'precision')} & {f(r.f1, 'f1')}")
        pl.append(f"{SHORT[i]} & {int(per[names[0]].iloc[i].support)} & " + " & ".join(cells) + " \\\\")
    (HERE / "tab_per_stage.tex").write_text("\n".join(pl) + "\n")
    print((HERE / "tab_learning.tex").read_text())
    print((HERE / "tab_per_stage.tex").read_text())
    for n in names:
        print(n, per[n][["stage", "recall", "precision", "f1", "roc_auc"]].round(2).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
