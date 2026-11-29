"""Approach (i): classify mitotic stage from per-cell heuristic features with a decision tree and an MLP.

Every feature set in data.features (e.g. topo = network descriptors, size = cell/mito volume only) is
trained on the same FOV-grouped train/val/test split. The tree's depth is chosen on validation; the MLP
trains with early stopping on validation balanced accuracy. Test cells are scored once at the end, and the
MLP's hidden layer gives each test cell an embedding for the representation analysis (R2).

    .lbp/bin/python scripts/train_heuristic.py
    .lbp/bin/python scripts/train_heuristic.py --optimizer adamw --lr 3e-3 --layers 3 --device mps
    .lbp/bin/python scripts/train_heuristic.py --set data.features=[all] train.epochs=500
    tensorboard --logdir runs/heuristic

Outputs runs/heuristic/<name>_<time>/: config.yaml, results.csv, metrics.json, TensorBoard events,
mlp_<set>.pt, embedding PCA figures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graph_feats.features import FEATURE_SETS, matrix  # noqa: E402
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.learn import config as C  # noqa: E402
from mitonet.learn import evaluation as E  # noqa: E402
from mitonet.learn import representation as R  # noqa: E402
from mitonet.learn.runtime import Logger, configure_mps, pick_device, run_dir, save_json, seed_everything  # noqa: E402
from mitonet.learn.split import resolve_split  # noqa: E402
from mitonet.learn.trainer import fit, predict, scores  # noqa: E402
from mitonet.nn import HeuristicMLP  # noqa: E402


def feature_matrix(t, spec: str):
    """A feature set of mitonet.graph_feats (size, topo, mito, ...), a column prefix of an extra table (ph, phn), or a
    '+'-joined union of both. Prefix columns are non-negative summaries: log1p-transformed."""
    parts = []
    for name in spec.split("+"):
        if name in FEATURE_SETS:
            parts.append(matrix(t, FEATURE_SETS[name]))
        else:
            cols = [c for c in t.columns if c.startswith(name + "_")]
            if not cols:
                raise ValueError(f"unknown feature set or column prefix: {name}")
            parts.append(np.log1p(np.clip(t[cols].to_numpy(float), 0, None)))
    return np.concatenate(parts, 1)


def standardise(X, tr):
    med = np.nanmedian(X[tr], 0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def run_tree(X, y, sp, tcfg, seed):
    from sklearn.tree import DecisionTreeClassifier

    best = (-1, None)
    for depth in tcfg["max_depth"]:
        for leaf in tcfg["min_samples_leaf"]:
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight=tcfg.get("class_weight"),
                                       random_state=seed).fit(X[sp["train"]], y[sp["train"]])
            s = scores(y[sp["val"]], m.predict(X[sp["val"]]))["balanced_accuracy"]
            if s > best[0]:
                best = (s, m, {"max_depth": depth, "min_samples_leaf": leaf})
    s, m, params = best
    return m, s, params


def main(argv=None):
    from rich.console import Console
    from rich.table import Table
    from torch.utils.data import DataLoader, TensorDataset

    ap = C.parser(__doc__, ROOT / "configs/learn/heuristic.yaml")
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
    out = run_dir(cfg, "heuristic")
    log = Logger(out, cfg)
    con.print(f"[bold]device[/] {device}   [bold]run[/] {out}")

    t = pd.read_csv(ROOT / cfg["data"]["dataset"] / "heuristic.csv")
    for extra in cfg["data"].get("extra_tables") or []:  # e.g. persistent-homology features, merged on cell_id
        e = pd.read_csv(ROOT / extra)
        t = t.merge(e[["cell_id"] + [c for c in e.columns if c.startswith(("ph_", "phn_"))]], on="cell_id", how="left")
    y = t.y.to_numpy()
    sp, split_src = resolve_split(cfg, ROOT, t.cell_id.to_numpy(), y, t.fov_id.to_numpy())
    con.print("cells per split: " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()) + f"  [dim]({split_src})[/]")
    rows, metrics, errors = [], {}, {}
    ids = {k: t.cell_id.to_numpy()[v] for k, v in sp.items()}

    def analyse_errors(name, part, yy, pred, proba):
        ev = E.evaluate(yy, pred, STAGES, proba=proba, cell_ids=ids[part])
        errors[f"{name}/{part}"] = E.write(ev, out, f"{name}_{part}", log, f"{name} · {part}")
        if part == "test":
            E.print_report(ev, con, name)
    for fs in cfg["data"]["features"]:
        X = standardise(feature_matrix(t, fs), sp["train"])

        # decision tree
        if "tree" in cfg.get("models", ["tree", "mlp"]):
            tree, val_s, params = run_tree(X, y, sp, cfg["tree"], cfg["run"]["seed"])
            te = scores(y[sp["test"]], tree.predict(X[sp["test"]]))
            rows.append({"features": fs, "model": "tree", "val_bacc": val_s, "test_bacc": te["balanced_accuracy"],
                         "test_macro_f1": te["macro_f1"], **{f"tree_{k}": v for k, v in params.items()}})
            log.scalars({"balanced_accuracy/test": te["balanced_accuracy"], "macro_f1/test": te["macro_f1"]}, 0, f"tree/{fs}/")
            for part in ("val", "test"):
                proba = np.zeros((len(sp[part]), len(STAGES)))
                proba[:, tree.classes_] = tree.predict_proba(X[sp[part]])
                analyse_errors(f"tree_{fs}", part, y[sp[part]], tree.predict(X[sp[part]]), proba)

        # MLP with classification head
        if "mlp" not in cfg.get("models", ["tree", "mlp"]):
            continue
        ds = {k: TensorDataset(torch.as_tensor(X[v]), torch.as_tensor(y[v])) for k, v in sp.items()}
        g = torch.Generator().manual_seed(cfg["run"]["seed"])
        loaders = {"train": DataLoader(ds["train"], cfg["train"]["batch_size"], shuffle=True, generator=g, drop_last=len(sp["train"]) % cfg["train"]["batch_size"] == 1),
                   "val": DataLoader(ds["val"], 256), "test": DataLoader(ds["test"], 256)}
        cw = None
        if cfg["train"].get("class_weighted_loss"):
            cnt = np.bincount(y[sp["train"]], minlength=len(STAGES)).astype(float)
            cw = torch.as_tensor(np.where(cnt > 0, cnt.sum() / (len(STAGES) * np.maximum(cnt, 1)), 0), dtype=torch.float32)
        model = HeuristicMLP(X.shape[1], len(STAGES), cfg["model"]["hidden"], cfg["model"]["layers"], cfg["model"]["dropout"])

        class _Prefixed:  # log each feature set under its own TensorBoard prefix
            def scalars(self, d, step, prefix=""):
                log.scalars(d, step, f"mlp/{fs}/")

        res = fit(model, loaders, cfg, device, _Prefixed(), cw, title=f"MLP · {fs}")
        p = predict(model, loaders["test"], device, embed=True)
        te = scores(p["y"], p["pred"])
        rows.append({"features": fs, "model": "mlp", "val_bacc": res["best_val_balanced_accuracy"],
                     "test_bacc": te["balanced_accuracy"], "test_macro_f1": te["macro_f1"], "epochs": res["epochs_run"]})
        analyse_errors(f"mlp_{fs}", "test", p["y"], p["pred"], p["logits"].softmax(1).numpy())
        pv = predict(model, loaders["val"], device)
        analyse_errors(f"mlp_{fs}", "val", pv["y"], pv["pred"], pv["logits"].softmax(1).numpy())
        rep = R.analyse(p["emb"], p["y"], STAGES, k=5)
        log.figure(f"embedding_pca/{fs}", R.plot(rep["pca"], p["y"], STAGES, f"MLP on {fs} features: held-out cells"))
        metrics[fs] = {k: v for k, v in rep.items() if k != "pca"}
        torch.save(model.state_dict(), out / f"mlp_{fs}.pt")

    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    save_json({"results": rows, "representation": metrics, "errors": errors, "splits": {k: len(v) for k, v in sp.items()},
               "split_source": split_src}, out / "metrics.json")
    log.close()

    tab = Table(title=f"Test set ({len(sp['test'])} cells, chance balanced accuracy {1 / len(STAGES):.2f})")
    for c in ["features", "model", "val bacc", "test bacc", "test macro-F1"]:
        tab.add_column(c)
    for r in rows:
        tab.add_row(r["features"], r["model"], f"{r['val_bacc']:.3f}", f"{r['test_bacc']:.3f}", f"{r['test_macro_f1']:.3f}")
    con.print(tab)
    for fs, m in metrics.items():
        con.print(f"R2 ({fs}): kNN stage purity {m['knn_purity']:.2f} (chance {m['knn_chance']:.2f}), "
                  f"silhouette {m['silhouette']:.2f}")
    con.print(f"[green]done[/]  tensorboard --logdir {out.parent}")
    return out


if __name__ == "__main__":
    main()
