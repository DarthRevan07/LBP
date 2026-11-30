"""Sweep tables -> intervals, figures and the report table (docs/SPEC_resolution_sweep.md, section 6).

    .lbp/bin/python scripts/analyze_sweep.py [--metrics n_comp N_eff] [--B 2000]

Panels (cell sets). In the reduced mode the full grid exists only for a subsample, so:
  r0_all     r0 on every cell                          -> theta(r0), ci_sampling
  kaxis_all  k-axis settings on every cell             -> theta vs k (both tau modes)
  <family>   all settings of a family (R, volpres, stress), on the cells that have every one of them
             -> theta_by_setting, ci_total, var_share_resolution, sign_stability
In the full mode the panels share one cell set. One set of FOV-bootstrap replicates (count vectors over
all cells) is drawn once and reused for every setting, so theta_b(r) is comparable across r.

Outputs under outputs/sweep/: theta_by_setting.csv, intervals.csv, report_table.csv / .tex,
lineage_by_k.csv, and figures in scripts/figures/sweep_*.png. Files under report/ are never touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet import degrade as dg  # noqa: E402
from mitonet import matching as mt  # noqa: E402

STAGE_ORDER = ["M1M2", "M3", "M4M5", "M6M7_single", "M6M7_complete"]
GRAPH_METRICS = ["n_junction", "n_tip", "total_length_um", "junctions_per_um", "tip_fraction", "cycle_rank",
                 "cycle_rank_per_um3", "mean_branch_length_um", "mean_width_um", "largest_cc_length_share"]
REPORT_R0 = {"M1M2": 1.19, "M3": 1.17, "M4M5": 1.15, "M6M7_single": 0.95}  # section 0 (STR-volume matching)


def setting_table(cfg) -> pd.DataFrame:
    grid = dg.settings_grid(cfg["grid"], stress=bool(cfg.get("stress", True)), volpres=bool(cfg.get("volpres", True)))
    rows = [{"setting_id": s.setting_id, "family": s.family, "k": s.k, "tau": s.tau, "tau_mode": s.tau_mode, "s": s.s,
             "conn": s.conn, "min_psf": s.min_psf, "channel": s.channel} for s in grid]
    t = pd.DataFrame(rows)
    t["k_axis"] = (t.s == 1) & (t.conn == 26) & (t.min_psf == 0) & (t.channel == "struct") & \
                  ((t.tau_mode == "vol") | (t.tau == 0.5)) & (t.family != "stress")
    return t.set_index("setting_id")


def theta_panel(wide: pd.DataFrame, settings: list[str], matches, counts_all, cell_pos, summary):
    """theta point and replicates for each setting on the cells that have all `settings`.

    wide: cell_id x setting_id metric table. Returns {setting: (point {stage: v}, reps {stage: (B,)})}.
    """
    sub = wide[settings].dropna()
    ids = sub.index.to_numpy()
    d = mt.MatchedDesign(ids, matches)
    cnt = counts_all[:, cell_pos[ids]].astype(np.float32)
    out = {}
    for sid in settings:
        x = sub[sid].to_numpy(float)
        out[sid] = (d.theta(x, summary=summary), d.theta(x, cnt, summary))
    return out, len(ids)


def main(argv=None):
    cfg = yaml.safe_load(open(ROOT / "configs/sweep.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", default=cfg.get("metrics", ["n_comp", "N_eff"]))
    ap.add_argument("--B", type=int, default=cfg["bootstrap"]["B"])
    ap.add_argument("--out", default=None, help="output dir (default: config paths.out)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / cfg["paths"]["out"]
    fig_dir = out / "figures" if a.out else ROOT / "scripts/figures"
    summary = cfg["summary"]
    rng = np.random.default_rng(cfg["bootstrap"]["seed"] + 1)

    cells = pd.read_parquet(out / "cells.parquet")
    if (out / "graph_cells.parquet").exists():  # graph pass ran: add its metrics (k-axis + stress settings only)
        gcl = pd.read_parquet(out / "graph_cells.parquet")
        cells = cells.merge(gcl, on=["cell_id", "setting_id"], how="left")
        a.metrics = list(dict.fromkeys(a.metrics + [m for m in GRAPH_METRICS if m in gcl]))
    matches = pd.read_parquet(out / "match_sets.parquet")
    st = setting_table(cfg)
    r0 = dg.R0.setting_id
    info = cells.drop_duplicates("cell_id").set_index("cell_id")[["stage", "fov_id"]]
    cell_pos = pd.Series(np.arange(len(info)), index=info.index)
    counts_all = mt.cluster_bootstrap(info.fov_id.to_numpy(), B=a.B, seed=cfg["bootstrap"]["seed"])

    theta_rows, interval_rows = [], []
    for metric in a.metrics:
        wide = cells.pivot(index="cell_id", columns="setting_id", values=metric)
        present = [s for s in st.index if s in wide.columns]
        panels = {"r0_all": [r0], "kaxis_all": [s for s in present if st.loc[s, "k_axis"]]}
        for fam in ["R", "volpres", "stress"]:
            panels[fam] = [s for s in present if st.loc[s, "family"] == fam]
        res = {}
        for name, sids in panels.items():
            if not sids:
                continue
            res[name], n_cells = theta_panel(wide, sids, matches, counts_all, cell_pos, summary)
            for sid, (pt, reps) in res[name].items():
                for stage, v in pt.items():
                    lo, hi = mt.percentile_ci(reps[stage])
                    theta_rows.append({"metric": metric, "panel": name, "n_cells": n_cells, "setting_id": sid, "stage": stage,
                                       "theta": v, "ci_lo": lo, "ci_hi": hi, **st.loc[sid].to_dict()})
        geo = mt.stage_effect(wide[r0].dropna(), matches, summary="geomean")
        stages = [s for s in STAGE_ORDER if s in res["r0_all"][r0][0]]
        for stage in stages:
            pt, reps = res["r0_all"][r0]
            row = {"metric": metric, "stage": stage, "theta_r0": pt[stage], "theta_r0_geomean": geo[stage],
                   "ci_sampling": mt.percentile_ci(reps[stage]), "n_treated_r0": int(matches[matches.stage == stage].cell_id.nunique())}
            for fam in ["R", "volpres"]:
                if fam not in res or len(res[fam]) < 2:
                    continue
                sids = list(res[fam])
                if any(stage not in res[fam][x][1] for x in sids):
                    continue  # no matched treated cell of this stage in the family's cell set
                T = np.stack([res[fam][s][1][stage] for s in sids])  # (n_settings, B)
                pts = np.array([res[fam][s][0][stage] for s in sids])
                cis = np.array([mt.percentile_ci(t) for t in T])
                pick = rng.integers(0, len(sids), T.shape[1])
                total = T[pick, np.arange(T.shape[1])]
                between = np.nanvar(np.nanmean(T, 1))
                within = np.nanmean(np.nanvar(T, 1))
                tag = "" if fam == "R" else f"_{fam}"
                row |= {f"ci_total{tag}": mt.percentile_ci(total),
                        f"var_share_resolution{tag}": between / (within + between),
                        f"sign_stability{tag}": float(np.mean(pts > 1)),
                        f"ci_excludes_1{tag}": float(np.mean((cis[:, 0] > 1) | (cis[:, 1] < 1))),
                        f"n_settings{tag}": len(sids)}
            interval_rows.append(row)

    theta = pd.DataFrame(theta_rows)
    theta.to_csv(out / "theta_by_setting.csv", index=False)
    iv = pd.DataFrame(interval_rows)
    fmt = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]" if isinstance(c, tuple) else ""  # noqa: E731
    for c in [c for c in iv.columns if c.startswith("ci_") and "excludes" not in c]:
        iv[c] = iv[c].map(fmt)
    iv.to_csv(out / "intervals.csv", index=False)

    rep = iv[["stage", "metric", "theta_r0", "ci_sampling"] + [c for c in ["ci_total", "var_share_resolution", "sign_stability"] if c in iv]]
    rep.to_csv(out / "report_table.csv", index=False)
    write_tex(rep, out / "report_table.tex")

    # section 0 check (expected to differ: the report matched on mitochondrial volume, this sweep on cell volume)
    meta_p = out / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    nc = iv[iv.metric == "n_comp"].set_index("stage").theta_r0
    meta["r0_vs_report"] = {s: {"sweep": round(float(nc[s]), 3), "report": v} for s, v in REPORT_R0.items() if s in nc}
    meta["summary_used"] = summary
    meta_p.write_text(json.dumps(meta, indent=2))

    figures(theta, out, fig_dir, cfg)
    print(rep.to_string(index=False))


def write_tex(rep: pd.DataFrame, path: Path):
    cols = list(rep.columns)
    head = {"stage": "Stage", "metric": "Metric", "theta_r0": r"$\theta(r_0)$", "ci_sampling": "CI sampling",
            "ci_total": "CI total", "var_share_resolution": "Res.\\ share", "sign_stability": r"$P(\theta>1)$"}
    lines = [r"\begin{tabular}{@{}" + "l" * 2 + "r" * (len(cols) - 2) + "@{}}", r"\toprule",
             " & ".join(head.get(c, c) for c in cols) + r" \\", r"\midrule"]
    for _, r in rep.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("--" if np.isnan(v) else f"{v:.2f}")
            else:
                cells.append("--" if v == "" or pd.isna(v) else str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def figures(theta: pd.DataFrame, out: Path, fig_dir: Path, cfg):
    fig_dir.mkdir(parents=True, exist_ok=True)
    stages = [s for s in STAGE_ORDER if s in set(theta.stage)]
    colors = dict(zip(STAGE_ORDER, plt.cm.tab10.colors))
    for metric in theta.metric.unique():
        t = theta[theta.metric == metric]
        # theta vs k: k-axis on all cells (both tau modes), band = range over the other factors of R at each k
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, mode in zip(axes, ["fixed", "vol"]):
            for s in stages:
                kk = t[(t.panel == "kaxis_all") & (t.stage == s) & (t.tau_mode == mode)].sort_values("k")
                ax.plot(kk.k, kk.theta, "o-", color=colors[s], label=s)
                ax.fill_between(kk.k, kk.ci_lo, kk.ci_hi, color=colors[s], alpha=0.12)
                fam = t[(t.panel == ("R" if mode == "fixed" else "volpres")) & (t.stage == s)]
                if not fam.empty:
                    g = fam.groupby("k").theta.agg(["min", "max"])
                    ax.vlines(g.index + 0.01 * stages.index(s), g["min"], g["max"], color=colors[s], lw=3, alpha=0.4)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set(xlabel="k (PSF FWHM multiplier)", title=f"tau {'fixed 0.5' if mode == 'fixed' else 'volume-preserving'}")
        axes[0].set_ylabel(f"theta ({metric})")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"sweep_theta_vs_k_{metric}.png", dpi=150)
        plt.close(fig)

        # specification curve over R
        R = t[t.panel == "R"]
        if not R.empty:
            fig, axes = plt.subplots(len(stages), 1, figsize=(10, 2.2 * len(stages)), sharex=True)
            for ax, s in zip(np.atleast_1d(axes), stages):
                r = R[R.stage == s].sort_values("theta").reset_index(drop=True)
                ax.errorbar(r.index, r.theta, yerr=[r.theta - r.ci_lo, r.ci_hi - r.theta], fmt=".", ms=3, lw=0.5, color=colors[s])
                ax.axhline(1, color="k", lw=0.8, ls=":")
                ax.set_ylabel(s, fontsize=8)
            np.atleast_1d(axes)[-1].set_xlabel("settings in R, sorted by theta")
            fig.suptitle(f"Specification curve: {metric}")
            fig.tight_layout()
            fig.savefig(fig_dir / f"sweep_spec_curve_{metric}.png", dpi=150)
            plt.close(fig)

    # component-volume CCDF at r0
    comps = pd.read_parquet(out / "components.parquet", filters=[("setting_id", "==", dg.R0.setting_id)], columns=["cell_id", "vol_um3"])
    stage_of = pd.read_parquet(out / "cells.parquet", columns=["cell_id", "stage"]).drop_duplicates("cell_id").set_index("cell_id").stage
    comps["stage"] = comps.cell_id.map(stage_of)
    fig, ax = plt.subplots(figsize=(5, 4))
    for s in ["M0"] + stages:
        v = np.sort(comps[comps.stage == s].vol_um3.to_numpy())
        if v.size:
            ax.loglog(v, 1 - np.arange(v.size) / v.size, label=s, color=colors.get(s, "k"))
    ax.axvline(dg.psf_volume_um3(1.0), color="grey", ls="--", lw=0.8)
    ax.set(xlabel="component volume (um^3)", ylabel="P(V >= v)", title="Component volume CCDF, r0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "sweep_component_ccdf_r0.png", dpi=150)
    plt.close(fig)

    # lineage vs k on the k axis
    st = setting_table(cfg)
    k_ids = st[st.k_axis].index.tolist()
    lin = pd.read_parquet(out / "lineage.parquet", filters=[("setting_id", "in", k_ids)], columns=["cell_id", "setting_id", "lineage"])
    frac = (lin.groupby(["setting_id", "cell_id"]).lineage.value_counts(normalize=True).unstack(fill_value=0)
            .groupby("setting_id").mean().join(st[["k", "tau_mode"]]))
    frac.to_csv(out / "lineage_by_k.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, mode in zip(axes, ["fixed", "vol"]):
        f = frac[frac.tau_mode == mode].sort_values("k")
        for c in ["kept", "merged", "split", "lost"]:
            if c in f:
                ax.plot(f.k, f[c], "o-", label=c)
        ax.set(xlabel="k", title=f"tau {mode}")
    axes[0].set_ylabel("mean fraction of native components")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "sweep_lineage_vs_k.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
