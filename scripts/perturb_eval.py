"""Test-time perturbation of trained graph models: how much does each prediction rest on node descriptors, on
connectivity, and on the presence of individual nodes? No retraining: each trained model (train_gnn.py run dir) is
scored on its held-out test cells while the input is perturbed.

Perturbations (stochastic ones repeated --repeats times with different seeds; mean and sd reported):
  none                      reference
  mask_q                    hide the whole input of a fraction q of nodes (descriptors -> training mean, i.e. 0 after
                            standardisation; coordinates -> frame origin). q = 1: the model sees connectivity only
  tips_p                    remove a fraction p of all nodes, drawn from tips attached to a junction, with their branch
                            (pieces and cycles intact; mimics missed small protrusions)
  drop_p                    remove a fraction p of nodes anywhere with their edges (cuts the network: fake fission)
  shuffle_features          permute node inputs among the nodes of each cell: same descriptors, wrong places
  no_edges                  delete every edge and treat every node as its own piece: a bag of nodes, no structure

Removal keeps each surviving node's stored descriptors, which were computed on the intact graph (degree, branch
lengths, betweenness...). Removal therefore tests what message passing and pooling make of the missing nodes, not a
re-measured network. Pieces are recomputed after removal, and own-frame coordinates are recomputed on the survivors.

    .lbp/bin/python scripts/perturb_eval.py runs/gnn/ablation_gat_mito_s0_<time> runs/gnn/full_gat_v2_<time>
    .lbp/bin/python scripts/perturb_eval.py --ablation runs/ablation/ablation_<time>     # every graph run of an ablation
Writes <run>/perturb/{perturb.csv, perturb.png} per run and, with several runs, runs/perturb/<time>/{all.csv, all.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from mitonet.learn.split import resolve_split  # noqa: E402
from mitonet.learn.trainer import predict, scores  # noqa: E402

MASK_Q = [0.15, 0.25, 0.5, 0.75, 1.0]
REMOVE_P = [0.1, 0.2, 0.3]


def _undirected(g):
    ei = g.edge_index
    keep = ei[0] <= ei[1]
    return ei[0][keep], ei[1][keep], keep


def _components(n, u, v):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    a = sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    return torch.as_tensor(connected_components(a, directed=False)[1], dtype=torch.long)


def remove_nodes(g, drop: np.ndarray, frame: str):
    """Subgraph on the surviving nodes; pieces recomputed; own-frame coords recomputed if used."""
    from train_gnn import mito_frame

    keep = torch.ones(g.num_nodes, dtype=torch.bool)
    keep[torch.as_tensor(drop, dtype=torch.long)] = False
    new_id = torch.full((g.num_nodes,), -1, dtype=torch.long)
    new_id[keep] = torch.arange(int(keep.sum()))
    ok = keep[g.edge_index[0]] & keep[g.edge_index[1]]
    h = g.clone()
    h.x, h.pos, h.coords = g.x[keep], g.pos[keep], g.coords[keep]
    h.edge_index, h.edge_attr = new_id[g.edge_index[:, ok]], g.edge_attr[ok]
    h.num_nodes = int(keep.sum())
    u, v, _ = _undirected(h)
    h.comp = _components(h.num_nodes, u.numpy(), v.numpy())
    if frame == "mito":
        h.coords = mito_frame(h.pos)
    return h


def perturb(g, kind: str, level: float, rng: np.random.Generator, frame: str):
    n = g.num_nodes
    if kind == "none":
        return g
    if kind == "mask":
        h = g.clone()
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.as_tensor(rng.choice(n, max(1, int(round(level * n))), replace=False))] = True
        h.x = torch.where(m[:, None], torch.zeros_like(h.x), h.x)
        h.coords = torch.where(m[:, None], torch.zeros_like(h.coords), h.coords)
        return h
    if kind == "tips":
        u, v, _ = _undirected(g)
        u, v = u.numpy(), v.numpy()
        deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
        te = (deg[u] == 1) ^ (deg[v] == 1)
        tip, other = np.where(deg[u] == 1, u, v)[te], np.where(deg[u] == 1, v, u)[te]
        cand = np.unique(tip[deg[other] >= 3])
        k = min(int(round(level * n)), len(cand))
        return remove_nodes(g, rng.choice(cand, k, replace=False) if k else np.array([], int), frame)
    if kind == "drop":
        return remove_nodes(g, rng.choice(n, min(int(round(level * n)), n - 1), replace=False), frame)
    if kind == "shuffle_features":
        h = g.clone()
        perm = torch.as_tensor(rng.permutation(n))
        h.x = g.x[perm]
        return h
    if kind == "no_edges":
        h = g.clone()
        h.edge_index = torch.zeros((2, 0), dtype=torch.long)
        h.edge_attr = g.edge_attr[:0]
        h.comp = torch.arange(n)
        return h
    raise ValueError(kind)


def load_run(run: Path):
    """Rebuild the model and its held-out test graphs exactly as train_gnn.py did."""
    import train_gnn as T

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ds = ROOT / cfg["data"]["dataset"]
    graphs = torch.load(ds / "graphs.pt", weights_only=False)
    names = json.loads((ds / "feature_names.json").read_text())
    y = np.array([int(g.y) for g in graphs])
    sp, _ = resolve_split(cfg, ROOT, [g.cell_id for g in graphs], y, np.array([g.fov_id for g in graphs]))
    graphs, cols = T.prepare(graphs, names, cfg["data"]["node_features"], sp["train"])
    frame = cfg["embedding"].get("coord_frame", "cell") if cfg["embedding"]["use_coords"] else "none"
    if frame == "mito":
        for g in graphs:
            g.coords = T.mito_frame(g.pos)
    model = T.build(cfg, len(cols))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    return cfg, model, [graphs[i] for i in sp["test"]], frame, cols


def label(run: Path, cfg: dict, frame: str, cols) -> str:
    ctx = any(c.startswith("context") for c in cols)
    tier = "full" if ctx or frame == "cell" else ("mito_arr" if frame == "mito" else "mito")
    return f"{cfg['model']['arch']}/{tier}"


def evaluate(run: Path, repeats: int, con) -> pd.DataFrame:
    from torch_geometric.loader import DataLoader

    cfg, model, test, frame, cols = load_run(run)
    name = label(run, cfg, frame, cols)
    plan = [("none", 0.0)] + [("mask", q) for q in MASK_Q] + [("tips", p) for p in REMOVE_P] + \
           [("drop", p) for p in REMOVE_P] + [("shuffle_features", 0.0), ("no_edges", 0.0)]
    rows = []
    with con.status(f"[bold]{name}[/] perturbing {len(test)} test cells...") as st:
        for kind, level in plan:
            reps = 1 if kind in ("none", "no_edges") else repeats
            for r in range(reps):
                st.update(f"[bold]{name}[/] {kind} {level:g} (repeat {r + 1}/{reps})")
                rng = np.random.default_rng(1000 * r + 7)
                pert = [perturb(g, kind, level, rng, frame) for g in test]
                p = predict(model, DataLoader(pert, 64), "cpu")
                rows.append({"model": name, "run": str(run), "perturbation": kind, "level": level, "repeat": r, **scores(p["y"], p["pred"])})
    df = pd.DataFrame(rows)
    out = run / "perturb"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "perturb.csv", index=False)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "perturbation", "level"], sort=False)
    s = g.agg(bacc=("balanced_accuracy", "mean"), bacc_sd=("balanced_accuracy", "std"), f1=("macro_f1", "mean")).reset_index()
    ref = s[s.perturbation == "none"].set_index("model").bacc
    s["drop_vs_clean"] = s.bacc - s.model.map(ref)
    return s


def plot(s: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for m, d in s.groupby("model", sort=False):
        ref = float(d[d.perturbation == "none"].bacc.iloc[0])
        for a, kind, xs in ((ax[0], "mask", [0] + MASK_Q), (ax[1], "tips", [0] + REMOVE_P), (ax[2], "drop", [0] + REMOVE_P)):
            dd = d[d.perturbation == kind]
            yv = [ref] + list(dd.bacc)
            sd = [0] + list(dd.bacc_sd.fillna(0))
            a.errorbar(xs, yv, yerr=sd, marker="o", ms=3, lw=1, capsize=2, label=m)
        nb = d[d.perturbation == "no_edges"].bacc
        if len(nb):
            ax[0].scatter([1.05], nb, marker="x", s=25)
    for a, t in zip(ax, ("node inputs masked (fraction)", "tips removed (fraction of nodes)", "random nodes removed (fraction)")):
        a.axhline(1 / 6, color="k", ls="--", lw=0.6)
        a.set_xlabel(t)
        a.set_ylim(0, 1)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("test balanced accuracy")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].text(1.05, 0.03, "× no edges", fontsize=7, ha="right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    from rich.console import Console
    from rich.table import Table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--ablation", help="runs/ablation/<dir>: evaluate every graph-model run listed in its runs.json")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args(argv)
    con = Console()
    runs = [Path(r) if Path(r).is_absolute() else ROOT / r for r in a.runs]
    if a.ablation:
        rj = json.loads((ROOT / a.ablation / "runs.json").read_text()) if not Path(a.ablation).is_absolute() else json.loads((Path(a.ablation) / "runs.json").read_text())
        runs += [Path(v) for k, v in rj.items() if not k.startswith("tree")]
    torch.set_grad_enabled(False)
    all_df = pd.concat([evaluate(r, a.repeats, con) for r in runs], ignore_index=True)
    s = summarise(all_df)
    out = runs[0] / "perturb" if len(runs) == 1 else ROOT / "runs/perturb" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out / "all.csv", index=False)
    s.to_csv(out / "summary.csv", index=False)
    plot(s, out / "perturb.png")
    tab = Table(title="Test balanced accuracy under perturbation (mean over repeats; Δ vs clean)")
    models = list(dict.fromkeys(s.model))
    tab.add_column("perturbation")
    for m in models:
        tab.add_column(m, justify="right")
    for (kind, level), d in s.groupby(["perturbation", "level"], sort=False):
        cells = []
        for m in models:
            r = d[d.model == m]
            cells.append("–" if r.empty else f"{r.bacc.iloc[0]:.3f} ({r.drop_vs_clean.iloc[0]:+.3f})")
        tab.add_row(f"{kind} {level:g}" if level else kind, *cells)
    con.print(tab)
    con.print(f"[green]wrote[/] {out}")


if __name__ == "__main__":
    main()
