"""Cell embeddings of trained graph models for every cell (train, val, test): UMAP + HDBSCAN.

The model is rebuilt from the run's config.yaml with the run's weights (best.pt); embeddings are the readout vector
(model.embed). The models were trained with stage labels, so their training cells cluster by construction: the
held-out (val + test) cells are the fair test, and the metrics are reported per split.

    .lbp/bin/python scripts/embed_clusters.py --runs runs/gnn/full_gat_v2_20261129-170940 runs/gnn/ablation_gat_mito_s0_20261129-183256 \
        --labels "GAT, full context" "GAT, mitochondria only"
Writes outputs/learn/embed_clusters/<name>/: fig_umap.png, metrics.json, per-cell table (embeddings_2d.csv).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.learn.split import resolve_split  # noqa: E402
from mitonet.learn.trainer import predict  # noqa: E402
import train_gnn as T  # noqa: E402

SHORT = ["M0", "M1–2", "M3", "M4–5", "M6–7s", "M6–7c"]
COL = ["#9e9e9e", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def embed_all(run: Path):
    """Rebuild the run's model and inputs exactly as train_gnn.py did; return per-cell embeddings and labels."""
    from torch_geometric.loader import DataLoader

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ds = ROOT / cfg["data"]["dataset"]
    graphs = torch.load(ds / "graphs.pt", weights_only=False)
    names = json.loads((ds / "feature_names.json").read_text())
    y = np.array([int(g.y) for g in graphs])
    fov = np.array([g.fov_id for g in graphs])
    sp, _ = resolve_split(cfg, ROOT, [g.cell_id for g in graphs], y, fov)
    graphs, cols = T.prepare(graphs, names, cfg["data"]["node_features"], sp["train"])  # scaling fitted on train
    cfg["_extra_dim"] = T.attach_extras(graphs, cfg["model"].get("extras"), sp["train"], ds)
    if cfg["embedding"].get("coord_frame", "cell") == "mito":
        for g in graphs:
            g.coords = T.mito_frame(g.pos)
    model = T.build(cfg, len(cols))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    part = np.empty(len(graphs), dtype=object)
    for k, idx in sp.items():
        part[idx] = k
    p = predict(model, DataLoader(graphs, 64), "cpu", embed=True)
    return p["emb"], p["y"], p["pred"], part, np.array([g.cell_id for g in graphs]), fov


def cluster(emb, seed=0):
    import umap
    from sklearn.cluster import HDBSCAN
    from sklearn.preprocessing import StandardScaler

    z = StandardScaler().fit_transform(emb)
    u2 = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, random_state=seed).fit_transform(z)
    u10 = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, random_state=seed).fit_transform(z)
    lab = HDBSCAN(min_cluster_size=40, min_samples=10).fit_predict(u10)
    return u2, lab


def knn_agreement(emb, y, held, k=15):
    """Held-out cells: share of their k nearest training cells (standardised embedding) with the same stage,
    averaged per stage (chance 1/6 under balanced stages)."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(emb[~held])
    tr, te = sc.transform(emb[~held]), sc.transform(emb[held])
    idx = NearestNeighbors(n_neighbors=k).fit(tr).kneighbors(te, return_distance=False)
    agree = (y[~held][idx] == y[held][:, None]).mean(1)
    return float(np.mean([agree[y[held] == c].mean() for c in np.unique(y[held])]))


def scores(y, lab, mask, rng, n_perm=500):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    y, lab = y[mask], lab[mask]
    keep = lab >= 0  # noise points excluded from ARI / NMI
    a = ari(y[keep], lab[keep]) if keep.sum() > 1 else float("nan")
    null = np.array([ari(rng.permutation(y[keep]), lab[keep]) for _ in range(n_perm)])
    return {"n": int(mask.sum()), "noise_frac": float(1 - keep.mean()), "ARI": float(a),
            "NMI": float(nmi(y[keep], lab[keep])), "ARI_p": float((1 + (null >= a).sum()) / (1 + n_perm))}


def simple_figure(tab, metrics, labels, path, ncols=4):
    """Paper figure: one panel per model, every cell coloured by stage (M0 faint, drawn first), held-out ARI in the title."""
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    nrows = -(-len(labels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.85 * nrows + 0.3), squeeze=False, constrained_layout=True)
    for ax, name in zip(axes.flat, labels):
        t = tab[tab.model == name]
        for i, st in enumerate(STAGES):
            m = t[t.stage == st]
            ax.scatter(m.umap1, m.umap2, s=0.8 if i == 0 else 1.6, c=COL[i], alpha=0.3 if i == 0 else 0.8, lw=0, rasterized=True,
                       label=SHORT[i])
        ax.set_title(f"{name}\nkNN {metrics[name]['knn_agreement_held_out']:.2f} · ARI {metrics[name]['held_out']['ARI']:.2f}",
                     fontsize=7, linespacing=1.3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False, markerscale=5, fontsize=7, handletextpad=0.2)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--name", default="gat_full_vs_mito")
    ap.add_argument("--ncols", type=int, default=4)
    a = ap.parse_args()
    labels = a.labels or [Path(r).name for r in a.runs]
    out = ROOT / "outputs/learn/embed_clusters" / a.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    n = len(a.runs)
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.3 * n), squeeze=False, constrained_layout=True)
    metrics, tables = {}, []
    for row, (run, name) in enumerate(zip(a.runs, labels)):
        emb, y, pred, part, cid, fov = embed_all(Path(run))
        u2, lab = cluster(emb)
        held = part != "train"
        metrics[name] = {"run": run, "clusters": int(lab.max() + 1), "knn_agreement_held_out": knn_agreement(emb, y, held),
                         **{k: scores(y, lab, m, rng) for k, m in (("all", np.ones_like(held)), ("train", ~held), ("held_out", held))}}
        tab = pd.DataFrame({"cell_id": cid, "stage": [STAGES[i] for i in y], "pred": [STAGES[i] for i in pred],
                            "split": part, "fov": fov, "umap1": u2[:, 0], "umap2": u2[:, 1], "hdbscan": lab, "model": name})
        tables.append(tab)
        ct = pd.crosstab(tab[held].hdbscan, tab[held].stage).reindex(columns=STAGES, fill_value=0)
        metrics[name]["held_out_crosstab"] = ct.to_dict()
        print(f"\n== {name}: {metrics[name]['clusters']} clusters, held-out kNN agreement {metrics[name]['knn_agreement_held_out']:.2f}")
        for k in ("all", "train", "held_out"):
            s = metrics[name][k]
            print(f"  {k:9s} n={s['n']:5d} ARI {s['ARI']:.2f} (p={s['ARI_p']:.3f}) NMI {s['NMI']:.2f} noise {s['noise_frac']:.2f}")
        print("  held-out cells, cluster x stage:\n" + ct.to_string())

        # (1) all cells by stage, M0 drawn first and faint so the mitotic stages stay visible
        ax = axes[row, 0]
        order = np.argsort(y != 0, kind="stable")
        for i in range(len(STAGES)):
            m = y[order] == i
            ax.scatter(*u2[order][m].T, s=2 if i == 0 else 5, c=COL[i], alpha=0.25 if i == 0 else 0.8, lw=0, label=SHORT[i])
        ax.set_title(f"all {len(y)} cells by stage")
        ax.set_ylabel(name, fontsize=10, fontweight="bold")
        # (2) held-out cells only, by stage
        ax = axes[row, 1]
        ax.scatter(*u2[~held].T, s=2, c="0.9", lw=0)
        for i in range(len(STAGES)):
            m = held & (y == i)
            ax.scatter(*u2[m].T, s=4 if i == 0 else 9, c=COL[i], alpha=0.35 if i == 0 else 0.9, lw=0)
        s = metrics[name]["held_out"]
        ax.set_title(f"held-out {s['n']} cells (grey: train)  ARI {s['ARI']:.2f}")
        # (3) HDBSCAN clusters
        ax = axes[row, 2]
        ax.scatter(*u2[lab < 0].T, s=2, c="0.85", lw=0)
        ax.scatter(*u2[lab >= 0].T, s=3, c=lab[lab >= 0], cmap="tab10", lw=0)
        ax.set_title(f"HDBSCAN: {metrics[name]['clusters']} clusters (grey: noise)")
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].legend(markerscale=3, frameon=False, fontsize=7, loc="best")
    fig.savefig(out / "fig_umap.png", dpi=200)
    plt.close(fig)
    simple_figure(pd.concat(tables), metrics, labels, out / "fig_umap_grid.pdf", a.ncols)
    pd.concat(tables).to_csv(out / "embeddings_2d.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
