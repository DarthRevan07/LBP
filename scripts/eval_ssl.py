"""Evaluate self-supervised cell embeddings against baselines: does structure appear from network views alone?

Representations: SSL encoder, the same encoder untrained (random network), the heuristic network descriptors
(topo) and cell volumes only (size). Labels enter only here, after training.

  * linear probe: logistic regression on frozen-split train cells -> test balanced accuracy, macro-F1
  * kNN stage purity per stage on held-out cells (val + test) vs chance
  * UMAP (10-d, cosine) + HDBSCAN, with no stage information: number of clusters, noise, ARI / NMI vs stage,
    permutation null, stage-balanced ARI, cluster x stage table and enrichment over the base rate.
    Run on (a) the 2,770 labelled-dataset cells (all representations), (b) mitotic cells only, (c) all cells (SSL)
  * confounds: NMI(cluster, field of view), field-of-view kNN purity vs chance, R^2 of log cell volume
  * ordering: |Spearman(stage index, PC1)|

    .lbp/bin/python scripts/eval_ssl.py runs/ssl/<run> [--min-cluster-size 20]
Writes <run>/eval/{summary.csv, clustering.json, *_contingency.csv, *_umap.png, *_contingency.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graphs import STAGES  # noqa: E402

MITOTIC = STAGES[1:]


def zscore(X, ref=None):
    ref = X if ref is None else ref
    med = np.nanmedian(ref, 0)
    X, ref = np.where(np.isnan(X), med, X), np.where(np.isnan(ref), med, ref)
    return ((X - ref.mean(0)) / (ref.std(0) + 1e-8)).astype(np.float32)


def probe(X, y, tr, te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score

    Z = zscore(X, X[tr])
    m = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1).fit(Z[tr], y[tr])
    p = m.predict(Z[te])
    return float(balanced_accuracy_score(y[te], p)), float(f1_score(y[te], p, average="macro"))


def knn_purity(X, labels, k=10):
    from sklearn.neighbors import NearestNeighbors

    Z = zscore(X)
    idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Z).kneighbors(Z)[1][:, 1:]
    same = (labels[idx] == labels[:, None]).mean(1)
    return same


def cluster(X, mcs, seed=0):
    import umap
    from sklearn.cluster import HDBSCAN

    Z = zscore(X)
    u10 = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=seed).fit_transform(Z)
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=10).fit_predict(u10)
    u2 = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(Z)
    return lab, u2


def agreement(lab, y, n_perm=1000, n_bal=50, seed=0):
    """ARI / NMI between HDBSCAN labels (noise = its own group) and stages, permutation p-values, and the ARI on
    stage-balanced subsamples (each stage drawn down to the rarest stage's count), with its own null."""
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    rng = np.random.default_rng(seed)
    a, n_ = ari(y, lab), nmi(y, lab)
    null_a = np.array([ari(rng.permutation(y), lab) for _ in range(n_perm)])
    null_n = np.array([nmi(rng.permutation(y), lab) for _ in range(n_perm)])
    present = np.unique(y)
    k = min((y == s).sum() for s in present)
    bal, bal_null = [], []
    for _ in range(n_bal):
        idx = np.concatenate([rng.choice(np.flatnonzero(y == s), k, replace=False) for s in present])
        bal.append(ari(y[idx], lab[idx]))
        bal_null.append(ari(rng.permutation(y[idx]), lab[idx]))
    return {"ari": a, "nmi": n_, "ari_null_p95": float(np.quantile(null_a, 0.95)), "nmi_null_p95": float(np.quantile(null_n, 0.95)),
            "p_ari": float((null_a >= a).mean() + 1 / n_perm), "p_nmi": float((null_n >= n_).mean() + 1 / n_perm),
            "balanced_ari": float(np.mean(bal)), "balanced_ari_sd": float(np.std(bal)), "balanced_ari_null_p95": float(np.quantile(bal_null, 0.95))}


def contingency(lab, y, names):
    t = pd.crosstab(pd.Series(lab, name="cluster").map(lambda c: "noise" if c < 0 else f"C{c}"),
                    pd.Series([names[i] for i in y], name="stage"))
    t = t.reindex(columns=[s for s in names if s in t.columns])
    base = t.sum(0) / t.values.sum()
    enrich = (t.div(t.sum(1), axis=0) / base).round(2)
    return t, enrich


def plot(u2, y, lab, names, title, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    order = np.argsort([0 if names[i] == "M0" else 1 for i in y], kind="stable")  # mitotic cells drawn on top
    for s in np.unique(y):
        mm = y[order] == s
        ax[0].scatter(*u2[order][mm].T, s=4 if names[s] == "M0" else 9, alpha=0.35 if names[s] == "M0" else 0.85,
                      color=cmap(s), label=f"{names[s]} ({(y == s).sum()})", linewidths=0)
    ax[0].legend(markerscale=3, fontsize=8, frameon=False)
    ax[0].set_title("coloured by stage (not used for clustering)", fontsize=10)
    for c in np.unique(lab):
        mm = lab == c
        ax[1].scatter(*u2[mm].T, s=5, alpha=0.7, linewidths=0, color="lightgrey" if c < 0 else plt.get_cmap("tab20")(c % 20),
                      label="noise" if c < 0 else f"C{c}")
    if len(np.unique(lab)) <= 20:
        ax[1].legend(markerscale=3, fontsize=7, frameon=False, ncol=2)
    ax[1].set_title(f"HDBSCAN clusters ({(np.unique(lab) >= 0).sum()}, noise {np.mean(lab < 0):.0%})", fontsize=10)
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_enrichment(enrich, counts, title, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.2 * enrich.shape[1] + 2, 0.4 * enrich.shape[0] + 1.5), constrained_layout=True)
    im = ax.imshow(np.log2(enrich.clip(lower=1 / 8).values), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    for i in range(enrich.shape[0]):
        for j in range(enrich.shape[1]):
            ax.text(j, i, str(counts.values[i, j]), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(enrich.shape[1]), enrich.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(enrich.shape[0]), [f"{r} (n={counts.loc[r].sum()})" for r in enrich.index], fontsize=7)
    fig.colorbar(im, label="log2 enrichment over base rate")
    ax.set_title(title, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    from rich.console import Console
    from rich.table import Table
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import normalized_mutual_info_score as nmi
    from sklearn.model_selection import cross_val_score

    from mitonet.graph_feats.features import FEATURE_SETS, matrix

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--labelled", default="outputs/learn/datasets/full")
    ap.add_argument("--ssl-dataset", default="outputs/learn/datasets/ssl")
    ap.add_argument("--min-cluster-size", type=int, default=None, help="default max(15, n/100)")
    a = ap.parse_args(argv)
    con = Console()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    out = run / "eval"
    out.mkdir(exist_ok=True)

    meta = pd.read_csv(ROOT / a.ssl_dataset / "cells.csv")
    E = {k: np.load(run / f) for k, f in (("ssl", "embeddings.npz"), ("random_network", "embeddings_init.npz"))}
    lab_t = pd.read_csv(ROOT / a.labelled / "heuristic.csv")
    sp = json.loads((ROOT / a.labelled / "splits.json").read_text())
    pos = {c: i for i, c in enumerate(E["ssl"]["cell_id"])}
    missing = ~lab_t.cell_id.isin(list(pos))  # cells whose graph was empty at some resolution (dropped from the SSL build)
    if missing.any():
        print(f"note: {int(missing.sum())} labelled cells absent from the SSL dataset, excluded: {lab_t.cell_id[missing].tolist()}")
        lab_t = lab_t[~missing].reset_index(drop=True)
    rows_l = np.array([pos[c] for c in lab_t.cell_id])  # labelled cells inside the SSL arrays
    y = lab_t.y.to_numpy()
    fov = lab_t.fov_id.to_numpy()
    vol = np.log(lab_t.V_cell_um3.to_numpy())
    split = np.full(len(lab_t), "", object)
    for k, v in sp.items():
        split[np.isin(lab_t.cell_id, v)] = k
    tr, te, held = split == "train", split == "test", np.isin(split, ["val", "test"])

    reps = {"ssl": E["ssl"]["emb"][rows_l], "random_network": E["random_network"]["emb"][rows_l],
            "descriptors (topo)": matrix(lab_t, FEATURE_SETS["topo"]), "size only": matrix(lab_t, FEATURE_SETS["size"])}
    summary, clus = [], {}
    for name, X in reps.items():
        con.rule(f"[bold]{name}[/]  ({X.shape[1]} dims)")
        bacc, f1 = probe(X, y, tr, te)
        pur = knn_purity(X[held], y[held])
        yh = y[held]
        chance = float(sum(((yh == s).mean()) ** 2 for s in np.unique(yh)))
        per_stage = {STAGES[s]: float(pur[yh == s].mean()) for s in np.unique(yh)}
        fov_pur = float(knn_purity(X, fov).mean())
        fov_chance = float(sum(((fov == f).mean()) ** 2 for f in np.unique(fov)))
        r2_vol = float(cross_val_score(RidgeCV(alphas=np.logspace(-2, 3, 12)), zscore(X), vol, cv=5, scoring="r2").mean())
        pc1 = np.linalg.svd(zscore(X) - 0, full_matrices=False)[0][:, 0]
        rho = float(abs(spearmanr(y, pc1).statistic))
        row = {"representation": name, "dims": X.shape[1], "probe_test_bacc": bacc, "probe_test_macro_f1": f1,
               "knn_purity_heldout": float(pur.mean()), "knn_chance": chance, **{f"knn_{k}": v for k, v in per_stage.items()},
               "fov_knn_purity": fov_pur, "fov_knn_chance": fov_chance, "volume_r2": r2_vol, "spearman_stage_pc1": rho}

        res = {}
        for scope, mm in (("labelled", np.ones(len(y), bool)), ("mitotic", y > 0)):
            mcs = a.min_cluster_size or max(15, int(mm.sum()) // 100)
            lab, u2 = cluster(X[mm], mcs)
            agr = agreement(lab, y[mm])
            agr.update({"n_clusters": int((np.unique(lab) >= 0).sum()), "noise": float((lab < 0).mean()),
                        "min_cluster_size": mcs, "nmi_fov": float(nmi(fov[mm], lab))})
            t, en = contingency(lab, y[mm], STAGES)
            tag = f"{name.split(' ')[0]}_{scope}"
            t.to_csv(out / f"{tag}_contingency.csv")
            en.to_csv(out / f"{tag}_enrichment.csv")
            plot(u2, y[mm], lab, STAGES, f"{name} · {scope} cells (n={mm.sum()})", out / f"{tag}_umap.png")
            plot_enrichment(en, t, f"{name} · {scope}: clusters x stage (numbers = cells)", out / f"{tag}_contingency.png")
            res[scope] = agr
            row.update({f"{scope}_{k}": v for k, v in agr.items() if k in ("n_clusters", "noise", "ari", "nmi", "p_ari", "balanced_ari", "balanced_ari_null_p95", "nmi_fov")})
            con.print(f"{scope}: {agr['n_clusters']} clusters, noise {agr['noise']:.0%} | ARI {agr['ari']:.3f} (null95 {agr['ari_null_p95']:.3f}, p {agr['p_ari']:.3f}) "
                      f"NMI {agr['nmi']:.3f} | balanced ARI {agr['balanced_ari']:.3f}±{agr['balanced_ari_sd']:.3f} (null95 {agr['balanced_ari_null_p95']:.3f}) | NMI(fov) {agr['nmi_fov']:.3f}")
            con.print(en.to_string())
        clus[name] = res
        con.print(f"probe test bacc {bacc:.3f}, macro-F1 {f1:.3f} | kNN purity {pur.mean():.3f} (chance {chance:.3f}) "
                  f"per stage {', '.join(f'{k} {v:.2f}' for k, v in per_stage.items())} | FOV purity {fov_pur:.3f} (chance {fov_chance:.3f}) "
                  f"| volume R2 {r2_vol:.2f} | |rho(stage, PC1)| {rho:.2f}")
        summary.append(row)

    # all cells (SSL only: labels never trained on, so using every cell is not circular)
    Xa, ya = E["ssl"]["emb"], E["ssl"]["y"]
    mcs = a.min_cluster_size or max(15, len(ya) // 100)
    lab, u2 = cluster(Xa, mcs)
    agr = agreement(lab, ya, n_perm=300)
    agr.update({"n_clusters": int((np.unique(lab) >= 0).sum()), "noise": float((lab < 0).mean()), "min_cluster_size": mcs})
    t, en = contingency(lab, ya, STAGES)
    t.to_csv(out / "ssl_allcells_contingency.csv")
    plot(u2, ya, lab, STAGES, f"SSL · all cells (n={len(ya)})", out / "ssl_allcells_umap.png")
    plot_enrichment(en, t, "SSL · all cells: clusters x stage", out / "ssl_allcells_contingency.png")
    clus["ssl"]["all_cells"] = agr
    np.savez(out / "ssl_allcells_umap.npz", umap2=u2, cluster=lab, cell_id=E["ssl"]["cell_id"], y=ya)
    con.rule("[bold]ssl · all cells")
    con.print(f"{agr['n_clusters']} clusters, noise {agr['noise']:.0%} | ARI {agr['ari']:.3f} (null95 {agr['ari_null_p95']:.3f}) NMI {agr['nmi']:.3f} | balanced ARI {agr['balanced_ari']:.3f}")
    con.print(en.to_string())

    S = pd.DataFrame(summary)
    S.to_csv(out / "summary.csv", index=False)
    (out / "clustering.json").write_text(json.dumps(clus, indent=1, default=float))
    tab = Table(title="Representations on the same cells (labels used only here)")
    for c in ["representation", "probe bacc", "kNN purity", "ARI (labelled)", "bal. ARI (lab.)", "ARI (mitotic)", "clusters lab/mit", "FOV NMI", "vol R²", "|ρ| PC1"]:
        tab.add_column(c)
    for r in summary:
        tab.add_row(r["representation"], f"{r['probe_test_bacc']:.3f}", f"{r['knn_purity_heldout']:.2f} ({r['knn_chance']:.2f})",
                    f"{r['labelled_ari']:.3f}", f"{r['labelled_balanced_ari']:.3f}", f"{r['mitotic_ari']:.3f}",
                    f"{r['labelled_n_clusters']}/{r['mitotic_n_clusters']}", f"{r['labelled_nmi_fov']:.2f}", f"{r['volume_r2']:.2f}", f"{r['spearman_stage_pc1']:.2f}")
    con.print(tab)
    con.print(f"[green]wrote[/] {out}")


if __name__ == "__main__":
    main()
