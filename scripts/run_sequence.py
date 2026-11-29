"""Train a sequence of GNN variants (one base config + per-run overrides) and tabulate them against each other.

    .lbp/bin/python scripts/run_sequence.py --config configs/learn/gcn_sequence.yaml
    .lbp/bin/python scripts/run_sequence.py --config configs/learn/gcn_sequence.yaml --only gcn_L2 --wandb
    .lbp/bin/python scripts/run_sequence.py --config configs/learn/gcn_sequence.yaml --dry-run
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


def main(argv=None):
    from rich.console import Console
    from rich.table import Table

    import train_gnn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/learn/gcn_sequence.yaml"))
    ap.add_argument("--only", nargs="+", help="run only these entries")
    ap.add_argument("--set", nargs="*", default=[], help="extra KEY=VALUE overrides applied to every run")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    seq = yaml.safe_load(open(a.config))
    con = Console()
    runs = {k: v for k, v in seq["runs"].items() if not a.only or k in a.only}
    out = ROOT / "runs/sequence" / f"{seq['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    rows = []
    for i, (name, ov) in enumerate(runs.items(), 1):
        argv_ = ["--config", str(ROOT / seq["base"]), "--name", name,
                 "--set", *[f"{k}={v}" for k, v in (ov or {}).items()], *a.set] + (["--wandb"] if a.wandb else [])
        con.rule(f"[bold]{i}/{len(runs)} · {name}")
        if a.dry_run:
            con.print(".lbp/bin/python scripts/train_gnn.py " + " ".join(argv_))
            continue
        d = train_gnn.main(argv_)
        j = json.loads((d / "metrics.json").read_text())
        h = pd.read_csv(d / "history.csv")
        rows.append({"run": name, **(ov or {}), "epochs": j["epochs_run"], "train_bacc_last": h["balanced_accuracy/train"].iloc[-1],
                     "val_bacc": j["best_val_balanced_accuracy"], "test_bacc": j["test"]["balanced_accuracy"],
                     "test_macro_f1": j["test"]["macro_f1"], "test_auc": j["errors"]["test"]["summary"].get("macro_roc_auc"),
                     "knn_purity": j["representation"]["knn_purity"], "dir": str(d)})
    if not rows:
        return
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    tab = Table(title="GCN sequence · same frozen test split (MLP on descriptors: test bacc 0.46)")
    for c in ["run", "epochs", "train bacc", "val bacc", "test bacc", "macro-F1", "AUC", "kNN purity"]:
        tab.add_column(c)
    for r in rows:
        tab.add_row(r["run"], str(r["epochs"]), f"{r['train_bacc_last']:.3f}", f"{r['val_bacc']:.3f}", f"{r['test_bacc']:.3f}",
                    f"{r['test_macro_f1']:.3f}", f"{r['test_auc']:.3f}", f"{r['knn_purity']:.2f}")
    con.print(tab)
    con.print(f"summary: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
