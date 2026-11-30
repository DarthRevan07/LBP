"""Terminal status tracker for training queues and other experiment processes.

    .lbp/bin/python scripts/status.py            # one snapshot
    .lbp/bin/python scripts/status.py --watch    # refresh every 10 s (Ctrl-C to quit)
Reads runs/queues/*/queue.json (scripts/run_queue.py) and each run's progress.json (written every epoch).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt_t(sec):
    if sec is None or sec != sec:
        return "–"
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def processes():
    out = subprocess.run(["ps", "-Ao", "pid,etime,command"], capture_output=True, text=True).stdout.splitlines()[1:]
    keep = []
    for line in out:
        if "scripts/" in line and ".py" in line and "zsh -c" not in line and "status.py" not in line:
            pid, et, *cmd = line.split()
            script = next((c.split("/")[-1] for c in cmd if c.endswith(".py")), "?")
            name = cmd[cmd.index("--name") + 1] if "--name" in cmd else ""
            keep.append((pid, et, script, name))
    return keep


def render(n_queues: int):
    from rich.console import Group
    from rich.table import Table

    parts = []
    queues = sorted((ROOT / "runs/queues").glob("*/queue.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:n_queues]
    for q in queues:
        Q = json.loads(q.read_text())
        t = Table(title=f"queue {q.parent.name}  ·  {Q['parallel']} in parallel", title_justify="left")
        for c, j in [("job", "left"), ("status", "left"), ("epoch", "right"), ("train bacc", "right"), ("best train", "right"),
                     ("val bacc", "right"), ("best val", "right"), ("s/epoch", "right"), ("elapsed", "right"), ("ETA", "right"), ("test bacc", "right")]:
            t.add_column(c, justify=j)
        for k, s in Q["jobs"].items():
            st = s["status"]
            colour = {"running": "yellow", "done": "green", "queued": "dim"}.get(st, "red")
            pr, test = {}, "–"
            d = s.get("run_dir")
            if d and (Path(d) / "progress.json").exists():
                pr = json.loads((Path(d) / "progress.json").read_text())
            if d and (Path(d) / "metrics.json").exists():
                test = f"{json.loads((Path(d) / 'metrics.json').read_text())['test']['balanced_accuracy']:.3f}"
            ep = f"{pr['epoch']}/{pr['epochs']}" if pr else "–"
            el = (s.get("ended") or time.time()) - s["started"] if s.get("started") else None
            eta = None
            if pr and st == "running":
                eta = min(pr["epochs"] - pr["epoch"], pr.get("patience_left", 1e9)) * pr["epoch_seconds"]
            if st == "running" and pr and time.time() - pr["updated"] > 600:
                st, colour = "stalled?", "red"
            f = lambda key: f"{pr[key]:.3f}" if pr and key in pr else "–"  # noqa: E731
            t.add_row(k, f"[{colour}]{st}[/]", ep, f("train"), f("best_train"), f("val"), f("best_val"),
                      f"{pr['epoch_seconds']:.1f}" if pr else "–", fmt_t(el), fmt_t(eta) if st == "running" else "–", test)
        parts.append(t)
    pt = Table(title="experiment processes", title_justify="left")
    for c in ("pid", "running for", "script", "name"):
        pt.add_column(c)
    for row in processes():
        pt.add_row(*row)
    parts.append(pt)
    parts.append(f"[dim]updated {time.strftime('%H:%M:%S')} · chance balanced accuracy 0.167 · Ctrl-C to quit[/]")
    return Group(*parts)


def main():
    from rich.console import Console
    from rich.live import Live

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=float, default=10)
    ap.add_argument("--queues", type=int, default=1, help="how many recent queues to show")
    a = ap.parse_args()
    con = Console()
    if not a.watch:
        con.print(render(a.queues))
        return
    with Live(render(a.queues), console=con, refresh_per_second=1, screen=False) as live:
        try:
            while True:
                time.sleep(a.every)
                live.update(render(a.queues))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
