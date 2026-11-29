"""Graph-level baseline: decision tree and MLP for every feature set, at native resolution by default.

    .lbp/bin/python scripts/train_graph_feats.py                       # r0, all feature sets
    .lbp/bin/python scripts/train_graph_feats.py --setting k2_t0.5_s1_c26_m0_struct
    .lbp/bin/python scripts/train_graph_feats.py --balance-m0 5        # keep <=5 M0 per mitotic cell

Writes outputs/learn/graph_feats/<setting>/scores.csv and confusion_<set>_<model>.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graph_feats import FEATURE_SETS, MODELS, build_table, evaluate  # noqa: E402
from mitonet.graph_feats.features import matrix  # noqa: E402
from mitonet.graphs import R0_SETTING, STAGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(ROOT / "outputs/sweep/shards"))
    ap.add_argument("--setting", default=R0_SETTING)
    ap.add_argument("--sets", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--balance-m0", type=float, default=0, help="subsample M0 to this many per mitotic cell (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs/learn/graph_feats"))
    a = ap.parse_args(argv)

    t = build_table(a.shards, a.setting)
    if a.balance_m0:
        n = int(a.balance_m0 * (t.stage != "M0").sum())
        m0 = t[t.stage == "M0"]
        t = pd.concat([t[t.stage != "M0"], m0.sample(min(n, len(m0)), random_state=a.seed)])
    print(t.stage.value_counts().reindex(STAGES).to_string())
    out = Path(a.out) / a.setting
    out.mkdir(parents=True, exist_ok=True)
    y, groups = t.y.to_numpy(), t.fov_id.to_numpy()
    rows = []
    for fs in a.sets:
        X = matrix(t, FEATURE_SETS[fs])
        for m in a.models:
            r = evaluate(X, y, groups, m, seed=a.seed)
            r["confusion"].rename(index=dict(enumerate(STAGES)), columns=dict(enumerate(STAGES))).to_csv(out / f"confusion_{fs}_{m}.csv")
            rows.append({"features": fs, "model": m, "n_cells": len(y), "balanced_accuracy": r["balanced_accuracy"],
                         "macro_f1": r["macro_f1"], "fold_bacc_sd": r["fold_bacc_sd"]})
            print(f"{fs:11s} {m:5s} bacc {r['balanced_accuracy']:.3f} ± {r['fold_bacc_sd']:.3f}  macroF1 {r['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print("chance (balanced):", round(1 / len(np.unique(y)), 3), "| wrote", out)


if __name__ == "__main__":
    main()
