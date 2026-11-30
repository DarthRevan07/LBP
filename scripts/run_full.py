"""Full training run from one config: dataset -> frozen split -> decision tree + MLP -> GCN -> GAT -> summary.

    .lbp/bin/python scripts/run_full.py                                   # configs/learn/full_run.yaml
    .lbp/bin/python scripts/run_full.py --steps heuristic gcn             # only these steps (dataset/split reused)
    .lbp/bin/python scripts/run_full.py --set models.gat.enabled=false dataset.per_stage.M0=800
    .lbp/bin/python scripts/run_full.py --resplit                         # deliberately make a new frozen split
    tensorboard --logdir runs

Steps: dataset, split, heuristic, gcn, gat, summary. Every model gets the same dataset, the same frozen split
(outputs/learn/datasets/<name>/splits.json), the same device and seed. Each model writes its own run directory
(TensorBoard events, checkpoint, metrics); the summary goes to runs/full/<name>_<time>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.learn import config as C  # noqa: E402
from mitonet.learn.split import make_frozen_split  # noqa: E402

STEPS = ["dataset", "split", "heuristic", "gcn", "gat", "summary"]


def flatten(d: dict, prefix: str = "") -> list[str]:
    """{'train': {'lr': 0.01}} -> ['train.lr=0.01'] (values as YAML flow)."""
    out = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out += flatten(v, key + ".")
        else:
            out.append(f"{key}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}")
    return out


def model_argv(cfg: dict, name: str, dataset_rel: str) -> list[str]:
    m = cfg["models"][name]
    sets = flatten(m.get("overrides", {})) + [
        f"data.dataset={dataset_rel}", "data.split_file=auto",
        f"run.name={cfg['run']['name']}_{name}", f"run.seed={cfg['run']['seed']}", f"run.device={cfg['run']['device']}",
        f"run.out={cfg['run']['out']}", f"log.wandb={str(cfg['log'].get('wandb', False)).lower()}",
        f"log.project={cfg['log'].get('project', 'mitonet')}"]
    if name == "heuristic":
        sets.append(f"data.features={json.dumps(cfg['features']['heuristic'])}")
    else:
        sets.append(f"data.node_features={json.dumps(cfg['features']['node'])}")
    return ["--config", str(ROOT / m["config"]), "--set", *sets]


def main(argv=None):
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/learn/full_run.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any entry of the run config")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--resplit", action="store_true", help="overwrite the frozen split")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the dataset")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and the per-model commands")
    a = ap.parse_args(argv)
    cfg = C.apply_overrides(C.load(a.config), a.set)
    if a.wandb:
        cfg["log"]["wandb"] = True
    con = Console()
    ds = cfg["dataset"]
    dataset_rel = f"outputs/learn/datasets/{ds['name']}"

    if a.dry_run:
        con.print(yaml.safe_dump(cfg, sort_keys=False))
        for m in ("heuristic", "gcn", "gat"):
            script = "train_heuristic.py" if m == "heuristic" else "train_gnn.py"
            con.print(f"[bold]{m}[/]: .lbp/bin/python scripts/{script} " + " ".join(model_argv(cfg, m, dataset_rel)))
        return

    summary_dir = Path(cfg["run"]["out"])
    summary_dir = (summary_dir if summary_dir.is_absolute() else ROOT / summary_dir) / "full" / f"{cfg['run']['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    con.print(Panel.fit(f"[bold]full run[/] {cfg['run']['name']}  ·  steps: {' → '.join(a.steps)}\n"
                        f"dataset {dataset_rel}  ·  device {cfg['run']['device']}  ·  seed {cfg['run']['seed']}\n"
                        f"summary → {summary_dir}"))
    runs = {}
    t_all = time.time()

    if "dataset" in a.steps:
        con.rule("[bold]1 · dataset")
        from build_graph_dataset import build

        build(ds["name"], ds.get("per_stage"), ds.get("max_per_fov"), ds["setting"], ds["seed"], ds["n_jobs"],
              force=a.rebuild, console=con)

    if "split" in a.steps or any(s in a.steps for s in ("heuristic", "gcn", "gat")):
        con.rule("[bold]2 · frozen split")
        sp = cfg["split"]
        path, split, created = make_frozen_split(ROOT / dataset_rel, sp["val"], sp["test"], sp["seed"], force=a.resplit)
        tab = Table(title=f"{'new' if created else 'existing'} split: {path.relative_to(ROOT)} (made {split['created']})")
        tab.add_column("split")
        for s in STAGES:
            tab.add_column(s, justify="right")
        tab.add_column("total", justify="right")
        for k in ("train", "val", "test"):
            c = split["counts"][k]
            tab.add_row(k, *[str(c[s]) for s in STAGES], str(sum(c.values())))
        con.print(tab)

    for step, script in (("heuristic", "train_heuristic"), ("gcn", "train_gnn"), ("gat", "train_gnn")):
        if step in a.steps and cfg["models"][step].get("enabled", True):
            con.rule(f"[bold]{3 + ['heuristic', 'gcn', 'gat'].index(step)} · {step}")
            mod = __import__(script)
            runs[step] = mod.main(model_argv(cfg, step, dataset_rel))

    if "summary" in a.steps and runs:
        con.rule("[bold]summary")
        rows = []
        if "heuristic" in runs:
            for r in json.loads((runs["heuristic"] / "metrics.json").read_text())["results"]:
                rows.append({"model": r["model"], "input": r["features"], "val_bacc": r["val_bacc"],
                             "test_bacc": r["test_bacc"], "test_macro_f1": r["test_macro_f1"], "run": str(runs["heuristic"])})
        for m in ("gcn", "gat"):
            if m in runs:
                j = json.loads((runs[m] / "metrics.json").read_text())
                rows.append({"model": m, "input": "+".join(cfg["features"]["node"]) + " + coords",
                             "val_bacc": j["best_val_balanced_accuracy"], "test_bacc": j["test"]["balanced_accuracy"],
                             "test_macro_f1": j["test"]["macro_f1"], "knn_purity": j["representation"]["knn_purity"],
                             "knn_chance": j["representation"]["knn_chance"], "run": str(runs[m])})
        res = pd.DataFrame(rows)
        res.to_csv(summary_dir / "summary.csv", index=False)
        tab = Table(title=f"Same frozen test split · chance balanced accuracy {1 / len(STAGES):.2f}")
        for c in ["model", "input", "val bacc", "test bacc", "test macro-F1", "kNN purity"]:
            tab.add_column(c)
        for r in rows:
            kp = f"{r['knn_purity']:.2f} (chance {r['knn_chance']:.2f})" if "knn_purity" in r else "–"
            tab.add_row(r["model"], r["input"], f"{r['val_bacc']:.3f}", f"{r['test_bacc']:.3f}", f"{r['test_macro_f1']:.3f}", kp)
        con.print(tab)
        (summary_dir / "runs.json").write_text(json.dumps({k: str(v) for k, v in runs.items()}, indent=1))
    con.print(f"[green]done in {(time.time() - t_all) / 60:.1f} min[/]  summary: {summary_dir}  ·  tensorboard --logdir {summary_dir.parent.parent}")


if __name__ == "__main__":
    main()
