"""Approach (ii): learned node embeddings (cell-frame coordinates + node descriptors) -> GCN or GAT ->
piece/cell pooling -> stage classifier. The pooled vector is the cell's representation (R2).

    .lbp/bin/python scripts/train_gnn.py --config configs/learn/gcn.yaml
    .lbp/bin/python scripts/train_gnn.py --config configs/learn/gat.yaml --device mps --epochs 300
    .lbp/bin/python scripts/train_gnn.py --config configs/learn/gcn.yaml --set data.node_features=[] embedding.use_coords=true
    .lbp/bin/python scripts/train_gnn.py --config configs/learn/gat.yaml --optimizer sgd --lr 0.01 --momentum 0.9
    tensorboard --logdir runs/gnn

Outputs runs/gnn/<name>_<time>/: config.yaml, best.pt, metrics.json, test_embeddings.npz, TensorBoard events
(training curves, PCA of held-out embeddings, embedding projector).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.learn import config as C  # noqa: E402
from mitonet.learn import evaluation as E  # noqa: E402
from mitonet.learn import representation as R  # noqa: E402
from mitonet.learn.runtime import Logger, configure_mps, pick_device, run_dir, save_json, seed_everything  # noqa: E402
from mitonet.learn.split import resolve_split  # noqa: E402
from mitonet.learn.trainer import fit, predict, scores  # noqa: E402
from mitonet.nn import GAT, GCN, EmbedThenGNN, NodeEmbedder  # noqa: E402
from mitonet.nn.extras import ExtrasHead  # noqa: E402
from mitonet.node_feats import select  # noqa: E402


def prepare(graphs, names, groups, train_idx):
    """Keep the chosen descriptor columns and standardise them with training-node statistics."""
    cols = list(select(pd.DataFrame(columns=names), groups).columns) if groups else []
    keep = [names.index(c) for c in cols]
    if keep:
        Xtr = torch.cat([graphs[i].x[:, keep] for i in train_idx])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    out = []
    for g in graphs:
        g = g.clone()
        g.x = ((g.x[:, keep] - mu) / sd).nan_to_num(0.0) if keep else torch.zeros(g.num_nodes, 0)
        out.append(g)
    return out, cols


def mito_frame(pos: torch.Tensor) -> torch.Tensor:
    """Coordinates from the mitochondria alone: origin at the skeleton's centroid, lateral axes along the principal
    axes of the skeleton's own (y, x) spread, everything divided by its RMS lateral radius. No nucleus or membrane."""
    c = pos - pos.mean(0)
    lat = c[:, 1:]
    if len(pos) > 2:
        _, _, vt = torch.linalg.svd(lat - lat.mean(0), full_matrices=False)
        lat = lat @ vt.T
    r = lat.pow(2).sum(1).mean().sqrt().clamp_min(1e-3)
    return torch.cat([c[:, :1], lat], 1) / r


def rotate_about_z(batch):
    """Random in-plane rotation and lateral flip of the cell-frame coordinates, independently per graph."""
    b = batch.clone()
    n = int(b.batch.max()) + 1
    theta = torch.rand(n) * 2 * torch.pi
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    c, s = torch.cos(theta)[b.batch], torch.sin(theta)[b.batch]
    a1, a2 = b.coords[:, 1], b.coords[:, 2] * flip[b.batch]
    b.coords = torch.stack([b.coords[:, 0], c * a1 - s * a2, s * a1 + c * a2], 1)
    return b


def attach_extras(graphs, kind, train_idx, ds):
    """g.extras: per-cell inputs appended to the GNN readout. counts: log1p of nodes, pieces, edges;
    descriptors: the mitochondria-only per-cell descriptors (graph_feats set 'mito'); ph / phn: persistent-homology
    summaries in um / size-normalised. '+'-joined combinations allowed. Standardised on training cells."""
    if not kind or kind == "none":
        return 0
    parts = []
    if "counts" in kind.split("+"):
        parts.append(np.array([[np.log1p(g.num_nodes), np.log1p(int(g.comp.max()) + 1 if g.num_nodes else 0),
                                np.log1p(g.edge_index.shape[1] / 2)] for g in graphs]))
    tokens = kind.split("+")
    for tok, fset in (("descriptors", "mito"), ("descriptors_all", "all")):  # all = mito descriptors + cell volume (membrane)
        if tok not in tokens:
            continue
        from mitonet.graph_feats.features import FEATURE_SETS, matrix

        t = pd.read_csv(ds / "heuristic.csv").set_index("cell_id").loc[[g.cell_id for g in graphs]].reset_index()
        X = matrix(t, FEATURE_SETS[fset])
        X = np.where(np.isnan(X), np.nanmedian(X[train_idx], 0), X)
        parts.append(X)
    for pre in ("ph", "phn"):  # persistent-homology summaries (scripts/build_ph_features.py), log1p
        if pre in kind.split("+"):
            f = pd.read_csv(ROOT / "outputs/learn/ph/full/features.csv").set_index("cell_id").loc[[g.cell_id for g in graphs]]
            cols = [c for c in f.columns if c.startswith(pre + "_")]
            parts.append(np.log1p(np.clip(f[cols].to_numpy(float), 0, None)))
    E = np.concatenate(parts, 1).astype(np.float32)
    mu, sd = E[train_idx].mean(0), E[train_idx].std(0) + 1e-6
    E = (E - mu) / sd
    for g, e in zip(graphs, E):
        g.extras = torch.from_numpy(e)[None]
    return E.shape[1]


def build(cfg, feat_dim):
    e, m = cfg["embedding"], cfg["model"]
    emb = NodeEmbedder(feat_dim, e["dim"], e["use_coords"], e["n_freq"], e["freq_scale"], e["learn_freq"], e["dropout"])
    common = dict(in_dim=e["dim"], n_classes=len(STAGES), hidden=m["hidden"], layers=m["layers"], dropout=m["dropout"],
                  cell_pool=m["cell_pool"], pieces=m["pieces"])
    if m["arch"] == "gcn":
        gnn = GCN(weighted=m.get("weighted", True), **common)
    elif m["arch"] == "gat":
        gnn = GAT(heads=m["heads"], edge_dim=m.get("edge_dim", 4), **common)
    elif m["arch"] == "sage":
        from mitonet.nn.sage import GraphSAGE

        gnn = GraphSAGE(aggr=m.get("aggr", "mean"), **common)
    elif m["arch"] == "deepsets":  # no message passing: edges are never read
        from mitonet.nn.deepsets import DeepSets

        gnn = DeepSets(e["dim"], len(STAGES), m["hidden"], m["layers"], m["dropout"], pieces=m.get("pieces", False))
    else:
        raise ValueError(f"model.arch must be gcn, gat, sage or deepsets, got {m['arch']}")
    model = EmbedThenGNN(emb, gnn)
    if cfg.get("_extra_dim"):
        model = ExtrasHead(model, gnn.readout.out_dim, cfg["_extra_dim"], len(STAGES), m.get("head_hidden", 64), m["dropout"])
    return model


def main(argv=None):
    from rich.console import Console
    from torch_geometric.loader import DataLoader

    ap = C.parser(__doc__, ROOT / "configs/learn/gcn.yaml")
    args = ap.parse_args(argv)
    cfg = C.resolve(args)
    con = Console()
    if args.dry_run:
        import yaml

        con.print(yaml.safe_dump(cfg, sort_keys=False))
        return
    configure_mps()
    seed_everything(cfg["run"]["seed"])
    device = pick_device(cfg["run"]["device"])

    ds = ROOT / cfg["data"]["dataset"]
    with con.status("[bold]loading graphs..."):
        graphs = torch.load(ds / "graphs.pt", weights_only=False)
        names = json.loads((ds / "feature_names.json").read_text())
    y = np.array([int(g.y) for g in graphs])
    fov = np.array([g.fov_id for g in graphs])
    sp, split_src = resolve_split(cfg, ROOT, [g.cell_id for g in graphs], y, fov)
    sub = cfg["data"].get("train_subset")
    if sub:  # memorisation test: train on a fixed random subset of the training cells
        sp["train"] = np.sort(np.random.default_rng(cfg["run"]["seed"]).choice(sp["train"], min(int(sub), len(sp["train"])), replace=False))
    graphs, cols = prepare(graphs, names, cfg["data"]["node_features"], sp["train"])
    cfg["_extra_dim"] = attach_extras(graphs, cfg["model"].get("extras"), sp["train"], ds)
    frame = cfg["embedding"].get("coord_frame", "cell")  # cell: nucleus-centred, cell axes | mito: mitochondria only
    if frame == "mito":
        for g in graphs:
            g.coords = mito_frame(g.pos)
    model = build(cfg, len(cols))
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)

    out = run_dir(cfg, "gnn")
    log = Logger(out, cfg)
    con.print(f"[bold]{cfg['model']['arch'].upper()}[/] {cfg['model']['layers']} layers, {n_par / 1e3:.0f}k params | "
              f"device {device} | node input: {cfg['embedding'].get('coord_frame', 'cell') + '-frame coords + ' if cfg['embedding']['use_coords'] else ''}{len(cols)} descriptors | "
              f"cells " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()) + f" [dim]({split_src})[/]")
    con.print(f"run {out}")

    g = torch.Generator().manual_seed(cfg["run"]["seed"])
    bs = cfg["train"]["batch_size"]
    loaders = {"train": DataLoader([graphs[i] for i in sp["train"]], bs, shuffle=True, generator=g),
               "val": DataLoader([graphs[i] for i in sp["val"]], 64),
               "test": DataLoader([graphs[i] for i in sp["test"]], 64)}
    cw = None
    if cfg["train"].get("class_weighted_loss"):
        cnt = np.bincount(y[sp["train"]], minlength=len(STAGES)).astype(float)
        cw = torch.as_tensor(np.where(cnt > 0, cnt.sum() / (len(STAGES) * np.maximum(cnt, 1)), 0), dtype=torch.float32)
    augment = rotate_about_z if cfg["embedding"]["use_coords"] and cfg["embedding"].get("augment_rotation") else None

    res = fit(model, loaders, cfg, device, log, cw, augment=augment, title=cfg["model"]["arch"].upper())
    torch.save(model.state_dict(), out / "best.pt")

    p = predict(model, loaders["test"], device, embed=True)
    te = scores(p["y"], p["pred"])
    rep = R.analyse(p["emb"], p["y"], STAGES, k=cfg["eval"]["knn_k"])
    log.scalars({"balanced_accuracy/test": te["balanced_accuracy"], "macro_f1/test": te["macro_f1"],
                 "knn_purity/test": rep["knn_purity"], "silhouette/test": rep["silhouette"]}, res["epochs_run"])
    log.figure("embedding_pca/test", R.plot(rep["pca"], p["y"], STAGES, f"{cfg['model']['arch'].upper()}: held-out cells"))
    log.embedding(p["emb"], [STAGES[i] for i in p["y"]])
    cell_ids = np.array([graphs[i].cell_id for i in sp["test"]])
    arch = cfg["model"]["arch"].upper()
    errors = {}
    for part, pp in (("test", p), ("val", predict(model, loaders["val"], device))):
        ids = np.array([graphs[i].cell_id for i in sp[part]])
        ev = E.evaluate(pp["y"], pp["pred"], STAGES, proba=pp["logits"].softmax(1).numpy(), cell_ids=ids)
        errors[part] = E.write(ev, out, part, log, f"{arch} · {part}", res["epochs_run"])
        if part == "test":
            E.print_report(ev, con, f"{arch} test")
    np.savez(out / "test_embeddings.npz", emb=p["emb"], y=p["y"], pred=p["pred"], cell_id=cell_ids)
    save_json({"test": te, "errors": errors, "representation": {k: v for k, v in rep.items() if k != "pca"},
               "best_val_balanced_accuracy": res["best_val_balanced_accuracy"], "epochs_run": res["epochs_run"],
               "node_feature_columns": cols, "params": n_par, "splits": {k: len(v) for k, v in sp.items()},
               "split_source": split_src},
              out / "metrics.json")
    pd.DataFrame(res["history"]).to_csv(out / "history.csv", index=False)
    log.close()

    con.print(f"[bold]test[/] ({len(sp['test'])} cells): balanced accuracy {te['balanced_accuracy']:.3f} "
              f"(chance {1 / len(STAGES):.2f}), macro-F1 {te['macro_f1']:.3f}")
    con.print(f"[bold]R2[/] kNN stage purity {rep['knn_purity']:.2f} (chance {rep['knn_chance']:.2f}), "
              f"silhouette {rep['silhouette']:.2f}, |Spearman(stage, PC1)| {rep['stage_order_spearman_pc1']:.2f}")
    con.print(f"[green]done[/]  tensorboard --logdir {out.parent}")
    return out


if __name__ == "__main__":
    main()
