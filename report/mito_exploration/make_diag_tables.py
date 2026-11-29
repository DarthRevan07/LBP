"""Tables for the underfitting diagnostics (GCN vs GAT, mitochondria-only inputs) and the feature-vector axis
(full descriptors | mito descriptors | PH | descriptors + PH, for tree, MLP, GCN, GAT), read from the run folders.
Unfinished runs appear as `running' / `queued'. Re-run after new results, then latexmk.

    .lbp/bin/python report/mito_exploration/make_diag_tables.py
Writes tab_diag.tex and tab_featvec.tex (complete table environments, \\input by main.tex).
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def latest(pattern):
    c = sorted(glob.glob(str(ROOT / pattern)))
    return Path(c[-1]) if c else None


def queue_jobs(name):
    q = latest(f"runs/queues/{name}_2*/queue.json")
    return json.loads(q.read_text())["jobs"] if q else {}


def run_result(d):
    """dict(train, val, test, state) for a train_gnn run dir (or None)."""
    if d is None:
        return {"state": "queued"}
    d = Path(d)
    if (d / "metrics.json").exists():
        j = json.loads((d / "metrics.json").read_text())
        h = pd.read_csv(d / "history.csv")
        return {"state": "done", "train": h["balanced_accuracy/train"].max(), "val": j["best_val_balanced_accuracy"],
                "test": j["test"]["balanced_accuracy"]}
    if (d / "progress.json").exists():
        p = json.loads((d / "progress.json").read_text())
        return {"state": "running", "train": p["best_train"], "val": p["best_val"], "epoch": p["epoch"]}
    return {"state": "running"}


def job(qname, key):
    s = queue_jobs(qname).get(key)
    if s is None:
        return {"state": "missing"}
    if s["status"] == "queued":
        return {"state": "queued"}
    return run_result(s.get("run_dir"))


def fmt(r, key):
    if r["state"] in ("queued", "missing"):
        return r"\textit{queued}" if key == "test" else ""
    if key == "test" and r["state"] != "done":
        return r"\textit{running}"
    v = r.get(key)
    if v is None:
        return ""
    s = f"{v:.2f}"
    return s if r["state"] == "done" else rf"\textit{{{s}}}"


def seeds(qname, prefix):
    """mean, sd, n of test bacc over finished seed jobs <prefix>_s*."""
    vals = [run_result(s.get("run_dir")) for k, s in queue_jobs(qname).items() if k.startswith(prefix + "_s")]
    t = [r["test"] for r in vals if r["state"] == "done"]
    return t, len(vals)


def fmt_seeds(t, n_planned):
    if not t:
        return r"\textit{running}" if n_planned else "--"
    s = f"{np.mean(t):.2f}"
    if len(t) > 1 and np.std(t, ddof=1) >= 0.005:  # trees are deterministic across seeds: no spread to show
        s += rf" $\pm$ {np.std(t, ddof=1):.2f}"
    if len(t) < n_planned:
        s += rf"$^{{{len(t)}/{n_planned}}}$"
    return s


def heuristic_seeds(features, model, prefix):
    out = []
    for f in sorted(glob.glob(str(ROOT / f"runs/heuristic/{prefix}_s*_2*/metrics.json"))):
        for r in json.loads(Path(f).read_text())["results"]:
            if r["features"] == features and r["model"] == model:
                out.append(r["test_bacc"])
    return out


def _num(cell):
    """Leading number of a finished cell ('0.53 $\\pm$ 0.02', '0.43$^{1/3}$'); None for italic / pending / '--'."""
    if not cell or cell.startswith("\\textit") or cell == "--":
        return None
    m = re.match(r"\s*([0-9.]+)", cell)
    return float(m.group(1)) if m else None


def bold_extreme(grid, axis):
    """Bold the largest finished value per column (axis=0) or per row (axis=1); ties all bold."""
    g = [list(r) for r in grid]
    lines = range(len(g[0])) if axis == 0 else range(len(g))
    for i in lines:
        cells = [(r, i) for r in range(len(g))] if axis == 0 else [(i, c) for c in range(len(g[i]))]
        vals = [_num(g[r][c]) for r, c in cells]
        ok = [v for v in vals if v is not None]
        if len(ok) < 2:
            continue
        top = f"{max(ok):.2f}"
        for (r, c), v in zip(cells, vals):
            if v is not None and f"{v:.2f}" == top:
                num = re.match(r"\s*([0-9.]+)", g[r][c]).group(1)
                g[r][c] = g[r][c].replace(num, f"\\textbf{{{num}}}", 1)
    return g


def main():
    abl_gcn = latest("runs/gnn/ablation_gcn_mito_s0_2*")
    abl_gat = latest("runs/gnn/ablation_gat_mito_s0_2*")

    # ---------------- diagnostics table
    rows = [("Mitochondria only (Table~\\ref{tab:ablation})", run_result(abl_gcn), run_result(abl_gat)),
            ("Memorise 200 training cells$^a$", job("diag", "mem_gcn"), job("diag", "mem_gat")),
            ("Wider and deeper$^b$", job("diag", "cap_gcn"), job("diag", "cap_gat")),
            ("Mean instead of sum pooling", job("diag", "mean_gcn"), job("diag", "mean_gat")),
            ("+ 3 counts (nodes, pieces, edges)", job("diag", "counts_gcn"), job("diag", "counts_gat")),
            ("+ mitochondrial descriptors", job("diag", "hybrid_gcn"), job("diag", "hybrid_gat"))]
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Why do the graph models fail on mitochondria alone? Each row changes one thing in the mitochondria-only "
         r"GCN and GAT of Table~\ref{tab:ablation} (12 node descriptors, no coordinates; same split and schedule). "
         r"Train, val: best balanced accuracy on training and validation cells during training; test: held-out cells "
         r"(chance 0.17). Bold: highest in each column. Italic: run still in progress (values so far). "
         r"$^a$No dropout, weight decay or early stopping, 300 epochs; validation and test are then expected to be low. "
         r"$^b$Hidden size 256, four layers, no dropout. Rows are single runs (seed 0); over three seeds the mitochondria-only "
         r"GAT scores 0.50 $\pm$ 0.02.}",
         r"\label{tab:diag}", r"\begin{tabular}{l|ccc|ccc}", r"\toprule",
         r"& \multicolumn{3}{c|}{GCN} & \multicolumn{3}{c}{GAT} \\",
         r"Setting & train & val & test & train & val & test \\", r"\midrule"]
    grid = [[fmt(r, k) for r in (a, b) for k in ("train", "val", "test")] for _, a, b in rows]
    grid = bold_extreme(grid, axis=0)  # best value in each column (each model and metric)
    for (lab, _, _), cells in zip(rows, grid):
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (HERE / "tab_diag.tex").write_text("\n".join(L) + "\n")

    # ---------------- seed pooling: a cell = several (queue, job) sources and/or run dirs
    def src_results(sources):
        out = []
        for src in sources:
            r = run_result(src) if isinstance(src, Path) else job(*src)
            out.append(r)
        return out

    def cell(sources):
        rs = src_results(sources)
        t = [r["test"] for r in rs if r["state"] == "done"]
        return fmt_seeds(t, len(rs))

    def seedset(qname, prefix, n=(1, 2)):
        return [(qname, f"{prefix}_s{i}") for i in n]

    def abl(pattern):
        d = latest(f"runs/gnn/{pattern}_2*")
        return [d] if d else []

    G = {  # graph-model cells, all seeds
        "gcn_mito": abl("ablation_gcn_mito_s0") + seedset("seeds", "gcn_mito"),
        "gcn_arr": abl("ablation_gcn_mito_arr_s0") + seedset("seeds", "gcn_arr"),
        "gat_mito": [("gatph", f"base_s{i}") for i in (0, 1, 2)],
        "gat_arr": abl("ablation_gat_mito_arr_s0") + seedset("seeds", "gat_arr"),
        "gcn_all": [("fv", "gcn_all")] + seedset("seeds", "gcn_all"),
        "gat_all": [("fv", "gat_all")] + seedset("seeds", "gat_all"),
        "gcn_desc": [("diag", "hybrid_gcn")] + seedset("seeds", "gcn_desc"),
        "gat_desc": [("diag", "hybrid_gat")] + seedset("seeds", "gat_desc"),
        "gcn_ph": [("fv", "gcn_ph")] + seedset("seeds", "gcn_ph"),
        "gat_ph": [("gatph", f"ph_s{i}") for i in (0, 1, 2)],
        "gcn_descph": [("fv", "gcn_descph")] + seedset("seeds", "gcn_descph"),
        "gat_descph": [("gatph", f"descph_s{i}") for i in (0, 1, 2)],
    }

    def h(feat, model, prefix):
        return fmt_seeds(heuristic_seeds(feat, model, prefix), 3)

    # ---------------- information-source ablation table
    full_gcn, full_gat = latest("runs/gnn/gcn_L2_2*"), latest("runs/gnn/full_gat_v2_2*")
    rows = {"Decision tree": [h("mito", "tree", "ph"), "--", h("all", "tree", "all")],
            "MLP": [h("mito", "mlp", "ph"), "--", h("all", "mlp", "all")],
            "GCN": [cell(G["gcn_mito"]), cell(G["gcn_arr"]), cell([full_gcn])],
            "GAT": [cell(G["gat_mito"]), cell(G["gat_arr"]), cell([full_gat])]}
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Information-source ablation: test balanced accuracy on the same 396 held-out cells (chance 0.17) as the "
         r"model's input grows. Hyperparameters are fixed per model. ``Arrangement'': coordinates in the network's own frame; "
         r"it does not apply to per-cell descriptors. ``Nucleus + membrane'' equals Table~\ref{tab:learning} (one run). "
         r"Mean $\pm$ s.d.\ over three seeds; superscript: seeds finished so far. Bold: highest in each row.}",
         r"\label{tab:ablation}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lccc}", r"\toprule",
         r"& Mitochondria & + arrangement & + nucleus \\", r"Model & only & (own frame) & + membrane \\", r"\midrule"]
    for m, v in rows.items():
        L.append(f"{m} & " + " & ".join(bold_extreme([v], axis=1)[0]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / "tab_ablation.tex").write_text("\n".join(L) + "\n")

    # ---------------- feature-vector table (test balanced accuracy)
    cols = {
        "Tree": [h("all", "tree", "all"), h("mito", "tree", "ph"), h("ph", "tree", "ph"), h("mito+ph", "tree", "ph"), "--"],
        "MLP": [h("all", "mlp", "all"), h("mito", "mlp", "ph"), h("ph", "mlp", "ph"), h("mito+ph", "mlp", "ph"), "--"],
        "GCN graph +": [cell(G["gcn_all"]), cell(G["gcn_desc"]), cell(G["gcn_ph"]), cell(G["gcn_descph"]), cell(G["gcn_mito"])],
        "GAT graph +": [cell(G["gat_all"]), cell(G["gat_desc"]), cell(G["gat_ph"]), cell(G["gat_descph"]), cell(G["gat_mito"])],
        "DeepSets nodes +": [cell([("ds", "flat_all")]), cell([("ds", "flat_desc")]), cell([("ds", "flat_ph")]),
                             cell([("ds", "flat_descph")]), cell([("ds", "flat")])],
    }
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{The feature-vector axis: test balanced accuracy (chance 0.17) for each cell-level feature vector. "
         r"Tree and MLP see only the vector; the graph models see the mitochondria-only graph and the vector appended to "
         r"their readout (last column: graph alone); DeepSets encodes each node on its own and pools them without any "
         r"message passing, the control for what connectivity adds (one seed). Full descriptors add cell volume (from the "
         r"membrane) to the mitochondrial descriptors; PH: the 62 persistent-homology summaries. Mean $\pm$ s.d.\ over "
         r"three seeds; superscript: seeds finished so far. Italic: in progress. Bold: best vector for each model.}",
         r"\label{tab:featvec}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccc}", r"\toprule",
         r"& (i) full & (ii) mito & (iii) & (iv) mito desc. & graph \\",
         r"Model & descriptors & descriptors & PH & + PH & alone \\", r"\midrule"]
    for m, v in cols.items():
        L.append(f"{m} & " + " & ".join(bold_extreme([v], axis=1)[0]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / "tab_featvec.tex").write_text("\n".join(L) + "\n")

    # ---------------- DeepSets controls
    ds = [("Bag of nodes, 12 descriptors", "flat"), ("Bag of nodes, node-local descriptors only", "flat_local6"),
          ("Nodes pooled per piece (piece membership known)", "pieces"), ("Bag of nodes + 3 counts", "flat_counts")]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{DeepSets controls (no message passing, mitochondria-only inputs, one seed): what connectivity adds. "
         r"Node-local descriptors drop the six node features computed from the graph (betweenness, piece length, ...). "
         r"Compare with the GAT, which passes messages along the skeleton (Table~\ref{tab:featvec}, last column).}",
         r"\label{tab:deepsets}", r"\begin{tabular}{lcc}", r"\toprule", r"Input to the set encoder & val & test \\", r"\midrule"]
    for lab, key in ds:
        r = job("ds", key)
        L.append(f"{lab} & {fmt(r, 'val')} & {fmt(r, 'test')}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / "tab_deepsets.tex").write_text("\n".join(L) + "\n")

    # ---------------- second split
    def heur_split(feat, model, prefix):
        out = {"val": [], "test": []}
        for f in sorted(glob.glob(str(ROOT / f"runs/heuristic/{prefix}_s*_2*/metrics.json"))):
            for r in json.loads(Path(f).read_text())["results"]:
                if r["features"] == feat and r["model"] == model:
                    out["val"].append(r["val_bacc"])
                    out["test"].append(r["test_bacc"])
        return out

    def vt(d, n):
        return [fmt_seeds(d["val"], n), fmt_seeds(d["test"], n)]

    def gat_vt(srcs):
        rs = src_results(srcs)
        return [fmt_seeds([r["val"] for r in rs if r["state"] == "done"], len(rs)),
                fmt_seeds([r["test"] for r in rs if r["state"] == "done"], len(rs))]

    rows = [("MLP, mito descriptors", vt(heur_split("mito", "mlp", "ph"), 3), vt(heur_split("mito", "mlp", "split2"), 3)),
            ("MLP, PH", vt(heur_split("ph", "mlp", "ph"), 3), vt(heur_split("ph", "mlp", "split2"), 3)),
            ("MLP, mito desc.\\ + PH", vt(heur_split("mito+ph", "mlp", "ph"), 3), vt(heur_split("mito+ph", "mlp", "split2"), 3)),
            ("GAT, graph alone", gat_vt(G["gat_mito"]), gat_vt([("split2", "gat_mito")])),
            ("GAT + PH", gat_vt(G["gat_ph"]), gat_vt([("split2", "gat_ph")])),
            ("GAT + mito desc.\\ + PH", gat_vt(G["gat_descph"]), gat_vt([("split2", "gat_descph")]))]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{The main mitochondria-only comparisons on a second frozen split (different fields of view; only 68 of "
         r"395 test cells shared with the first). Best validation and test balanced accuracy; split 1: three seeds, split 2: "
         r"three seeds for the MLP, one for the GAT.}",
         r"\label{tab:split2}", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{l|cc|cc}", r"\toprule",
         r"& \multicolumn{2}{c|}{split 1} & \multicolumn{2}{c}{split 2} \\", r"Model & val & test & val & test \\", r"\midrule"]
    for lab, a1, a2 in rows:
        L.append(f"{lab} & " + " & ".join(a1 + a2) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / "tab_split2.tex").write_text("\n".join(L) + "\n")

    print((HERE / "tab_diag.tex").read_text())
    print((HERE / "tab_featvec.tex").read_text())


if __name__ == "__main__":
    main()
