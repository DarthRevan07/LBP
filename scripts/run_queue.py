"""Run a queue of train_gnn.py jobs, several at a time, each in its own process, and keep a state file that
scripts/status.py renders. Jobs = base config + common + per-base + per-job overrides (see configs/learn/diagnostics.yaml).

    .lbp/bin/python scripts/run_queue.py --config configs/learn/diagnostics.yaml [--parallel 3] [--only mem_gcn mem_gat] [--wandb]
    .lbp/bin/python scripts/status.py --watch
State: runs/queues/<name>_<time>/queue.json (+ one log per job). Summary table at the end: summary.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".lbp/bin/python")


def job_argv(cfg, name, job, wandb):
    b = cfg["bases"][job["base"]]
    sets = {**cfg.get("common", {}), **b.get("set", {}), **(job.get("set") or {})}
    return [PY, str(ROOT / "scripts/train_gnn.py"), "--config", str(ROOT / b["config"]), "--name", f"{cfg['name']}_{name}",
            *(["--wandb"] if wandb else []), "--set", *[f"{k}={v}" for k, v in sets.items()]]


def find_run_dir(run_name: str, after: float | None):
    """Newest runs/gnn/<run_name>_<time>/ created after the job started."""
    c = [d for d in (ROOT / "runs/gnn").glob(f"{run_name}_2*") if d.is_dir() and (after is None or d.stat().st_mtime >= after - 5)]
    return str(max(c, key=lambda d: d.stat().st_ctime)) if c else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/learn/diagnostics.yaml"))
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    par = a.parallel or cfg.get("parallel", 2)
    jobs = {k: v for k, v in cfg["jobs"].items() if not a.only or k in a.only}
    qdir = ROOT / "runs/queues" / f"{cfg['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    qdir.mkdir(parents=True, exist_ok=True)
    state = {k: {"status": "queued", "argv": job_argv(cfg, k, v, a.wandb), "log": str(qdir / f"{k}.log")} for k, v in jobs.items()}
    env = {**os.environ, "OMP_NUM_THREADS": str(cfg.get("threads_per_job", 4)), "PYTHONUNBUFFERED": "1"}
    procs = {}

    def save():
        (qdir / "queue.json").write_text(json.dumps({"name": cfg["name"], "started": qdir.name, "parallel": par, "jobs": state}, indent=1))

    save()
    print(f"queue {qdir} · {len(jobs)} jobs · {par} in parallel · watch: .lbp/bin/python scripts/status.py --watch", flush=True)
    while any(s["status"] in ("queued", "running") for s in state.values()):
        for k, p in list(procs.items()):
            s = state[k]
            s["run_dir"] = s.get("run_dir") or find_run_dir(f"{cfg['name']}_{k}", s.get("started"))
            if p.poll() is not None:
                s["status"] = "done" if p.returncode == 0 else f"failed ({p.returncode})"
                s["ended"] = time.time()
                del procs[k]
                print(f"{k}: {s['status']}", flush=True)
        for k, s in state.items():
            if s["status"] == "queued" and len(procs) < par:
                s.update(status="running", started=time.time())
                procs[k] = subprocess.Popen(s["argv"], stdout=open(s["log"], "w"), stderr=subprocess.STDOUT, env=env, cwd=ROOT)
                print(f"{k}: started", flush=True)
        save()
        time.sleep(10)
    rows = []
    for k, s in state.items():
        d = s.get("run_dir")
        if d and (Path(d) / "metrics.json").exists():
            j = json.loads((Path(d) / "metrics.json").read_text())
            h = pd.read_csv(Path(d) / "history.csv")
            rows.append({"job": k, "epochs": j["epochs_run"], "best_train_bacc": h["balanced_accuracy/train"].max(),
                         "best_val_bacc": j["best_val_balanced_accuracy"], "test_bacc": j["test"]["balanced_accuracy"],
                         "test_macro_f1": j["test"]["macro_f1"], "dir": d})
        else:
            rows.append({"job": k, "status": s["status"]})
    pd.DataFrame(rows).to_csv(qdir / "summary.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["dir"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
