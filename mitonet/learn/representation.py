"""R2: do cells of one stage share a representation? Analyses of cell embeddings (held-out cells).

  knn_purity    share of each cell's k nearest neighbours (cosine) with the same stage; chance = sum p_c^2
  silhouette    cosine silhouette by stage
  stage_order   Spearman correlation between stage order (M0 < M1M2 < ... ) and the first PCA axis
  plot          2D PCA scatter coloured by stage (+ per-stage centroids)
"""

from __future__ import annotations

import numpy as np

STAGE_COLOURS = ["#7a7a7a", "#e45756", "#f2a541", "#2a9d8f", "#4c78a8", "#8e6bbf"]


def knn_purity(emb: np.ndarray, y: np.ndarray, k: int = 5) -> tuple[float, float]:
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(y) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)[:, 1:]
    purity = float((y[idx] == y[:, None]).mean())
    p = np.bincount(y) / len(y)
    return purity, float((p ** 2).sum())


def analyse(emb: np.ndarray, y: np.ndarray, stage_names: list[str], k: int = 5) -> dict:
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    purity, chance = knn_purity(emb, y, k)
    pc = PCA(2).fit_transform(emb)
    order = spearmanr(y, pc[:, 0]).statistic if len(np.unique(y)) > 1 else np.nan
    return {"knn_purity": purity, "knn_chance": chance,
            "silhouette": float(silhouette_score(emb, y, metric="cosine")) if len(np.unique(y)) > 1 else np.nan,
            "stage_order_spearman_pc1": float(abs(order)), "pca": pc}


def plot(pc: np.ndarray, y: np.ndarray, stage_names: list[str], title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for i, s in enumerate(stage_names):
        m = y == i
        if m.any():
            ax.scatter(pc[m, 0], pc[m, 1], s=18, alpha=0.75, color=STAGE_COLOURS[i % 6], label=s, edgecolor="none")
            ax.scatter(*pc[m].mean(0), s=140, marker="X", color=STAGE_COLOURS[i % 6], edgecolor="black", linewidth=0.7)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    return fig
