"""Information-source ablation (configs/learn/ablation.yaml): tree, MLP, GCN, GAT on mitochondria-only inputs,
+ mitochondrial arrangement, + nucleus/membrane context, with each model's hyperparameters fixed.

    .lbp/bin/python scripts/run_ablation.py                      # everything (finished runs in `reuse` are not retrained)
    .lbp/bin/python scripts/run_ablation.py --only gat --wandb
    .lbp/bin/python scripts/run_ablation.py --seeds 0 1 2        # repeat graph models over initialisation seeds
    .lbp/bin/python scripts/run_ablation.py --dry-run
Writes runs/ablation/<name>_<time>/{summary.csv, per_stage_f1.csv, runs.json}.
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


def main(argv=None):
    from rich.console import Console
    from rich.table import Table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/learn/ablation.yaml"))
    ap.add_argument("--only", nargs="+", choices=["heuristic", "gcn", "gat"])
    ap.add_argument("--tiers", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    seeds = a.seeds or cfg["seeds"]
    con = Console()
    out = ROOT / "runs/ablation" / f"{cfg['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    common = [f"data.dataset={cfg['dataset']}", "data.split_file=auto"]
    wb = ["--wandb"] if a.wandb else []
    jobs = []  # (model, tier, seed, script, argv | reuse dir)

    if not a.only or "heuristic" in a.only:
        h = cfg["heuristic"]
        sets = [s for v in h["features"].values() for s in v]
        jobs.append(("tree+mlp", "all", 0, "train_heuristic",
                     ["--config", str(ROOT / h["config"]), "--name", f"{cfg['name']}_heuristic", *wb, "--set", *common,
                      *[f"{k}={v}" for k, v in h["overrides"].items()], f"data.features=[{','.join(sets)}]"]))
    g = cfg["gnn"]
    for m in ("gcn", "gat"):
        if a.only and m not in a.only:
            continue
        for tier, tov in g["tiers"].items():
            if a.tiers and tier not in a.tiers:
                continue
            for seed in seeds:
                reuse = g.get("reuse", {}).get(f"{m}/{tier}") if seed == 0 else None
                if reuse:
                    jobs.append((m, tier, seed, None, ROOT / reuse))
                    continue
                sets = [f"{k}={v}" for k, v in {**g[m]["overrides"], **tov}.items()] + [f"run.seed={seed}"]
                jobs.append((m, tier, seed, "train_gnn", ["--config", str(ROOT / g[m]["config"]), "--name", f"{cfg['name']}_{m}_{tier}_s{seed}",
                                                          *wb, "--set", *common, *sets]))
    for i, (m, tier, seed, script, arg) in enumerate(jobs, 1):
        con.print(f"[bold]{i}/{len(jobs)}[/] {m} · {tier} · seed {seed}: " + (f"reuse {arg}" if script is None else f"{script}.py " + " ".join(arg)))
    if a.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    rows, per_stage, dirs = [], [], {}
    for i, (m, tier, seed, script, arg) in enumerate(jobs, 1):
        con.rule(f"[bold]{i}/{len(jobs)} · {m} · {tier} · seed {seed}")
        d = arg if script is None else __import__(script).main(arg)
        dirs[f"{m}/{tier}/s{seed}"] = str(d)
        j = json.loads((Path(d) / "metrics.json").read_text())
        if m == "tree+mlp":
            tier_of = {s: t for t, v in cfg["heuristic"]["features"].items() for s in v}
            for r in j["results"]:
                e = j["errors"][f"{r['model']}_{r['features']}/test"]
                rows.append({"model": r["model"], "tier": tier_of[r["features"]], "input": r["features"], "seed": 0, "val_bacc": r["val_bacc"],
                             **{k: e["summary"][k] for k in ("balanced_accuracy", "macro_f1", "cohen_kappa", "macro_roc_auc")},
                             "knn_purity": j["representation"].get(r["features"], {}).get("knn_purity") if r["model"] == "mlp" else None, "dir": str(d)})
                per_stage.append({"model": r["model"], "tier": tier_of[r["features"]], "input": r["features"], "seed": 0,
                                  **{p["stage"]: p["f1"] for p in e["per_class"]}})
        else:
            e = j["errors"]["test"]
            rows.append({"model": m, "tier": tier, "input": "+".join(j["node_feature_columns"][:0]) or tier, "seed": seed,
                         "val_bacc": j["best_val_balanced_accuracy"],
                         **{k: e["summary"][k] for k in ("balanced_accuracy", "macro_f1", "cohen_kappa", "macro_roc_auc")},
                         "knn_purity": j["representation"]["knn_purity"], "dir": str(d)})
            per_stage.append({"model": m, "tier": tier, "input": tier, "seed": seed, **{p["stage"]: p["f1"] for p in e["per_class"]}})
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)      # written after every run
        pd.DataFrame(per_stage).to_csv(out / "per_stage_f1.csv", index=False)
        (out / "runs.json").write_text(json.dumps(dirs, indent=1))

    S = pd.DataFrame(rows)
    agg = S.groupby(["model", "tier", "input"], sort=False).agg(n=("seed", "size"), bacc=("balanced_accuracy", "mean"), bacc_sd=("balanced_accuracy", "std"),
                                                                f1=("macro_f1", "mean"), kappa=("cohen_kappa", "mean"), auc=("macro_roc_auc", "mean"),
                                                                knn=("knn_purity", "mean")).reset_index()
    agg.to_csv(out / "summary_mean.csv", index=False)
    tab = Table(title="Information-source ablation · same frozen test split (396 cells, chance 0.17)")
    for c in ["model", "tier", "input", "seeds", "test bacc", "macro-F1", "κ", "AUC", "kNN"]:
        tab.add_column(c)
    for r in agg.itertuples():
        sd = f" ± {r.bacc_sd:.3f}" if r.n > 1 else ""
        tab.add_row(r.model, r.tier, r.input, str(r.n), f"{r.bacc:.3f}{sd}", f"{r.f1:.3f}", f"{r.kappa:.2f}", f"{r.auc:.3f}",
                    "–" if pd.isna(r.knn) else f"{r.knn:.2f}")
    con.print(tab)
    con.print(f"[green]wrote[/] {out}")


if __name__ == "__main__":
    main()
