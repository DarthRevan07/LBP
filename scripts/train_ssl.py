"""Self-supervised cell-graph embeddings: two augmented views per cell -> GINE encoder -> VICReg (+ masked-node
reconstruction). Stage labels are never used for training; val labels are read only for a monitoring probe.

    .lbp/bin/python scripts/train_ssl.py --config configs/learn/ssl.yaml
    .lbp/bin/python scripts/train_ssl.py --config configs/learn/ssl.yaml --name ssl_drop --set views.removal_mode=drop
    .lbp/bin/python scripts/train_ssl.py --config configs/learn/ssl.yaml --name ssl_k1 --set 'views.settings=[k1_t0.5_s1_c26_m0_struct]'
    .lbp/bin/python scripts/eval_ssl.py runs/ssl/<run>
    tensorboard --logdir runs/ssl

Outputs runs/ssl/<name>_<time>/: config.yaml, encoder.pt, embeddings.npz (every cell, clean k=1 view),
embeddings_init.npz (same encoder before training: the random-network baseline), history.csv, TensorBoard events.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitonet.graphs import STAGES  # noqa: E402
from mitonet.learn import config as C  # noqa: E402
from mitonet.learn.runtime import Logger, pick_device, run_dir, save_json, seed_everything  # noqa: E402
from mitonet.learn.trainer import GradClipper, make_scheduler  # noqa: E402
from mitonet.ssl.model import Decoder, Projector, SSLEncoder, effective_rank, masked_reconstruction, vicreg  # noqa: E402
from mitonet.ssl.views import make_view, node_features  # noqa: E402


class Normaliser:
    """Standardise node features (and reconstruction targets) and edge features with training-cell statistics."""

    def __init__(self, cells, setting, n=600, seed=0, vcfg=None):
        self.vcfg = {"inputs": (vcfg or {}).get("inputs", "mito")}
        rng = np.random.default_rng(seed)
        vs = [make_view(cells[i], rng, self.vcfg, setting) for i in rng.choice(len(cells), min(n, len(cells)), replace=False)]
        X = torch.cat([v.x for v in vs])
        E = torch.cat([v.edge_attr for v in vs])
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-6
        self.me, self.se = E.mean(0), E.std(0) + 1e-6

    def __call__(self, d):
        d.x = (d.x - self.mx) / self.sx
        d.x_target = (d.x_target - self.mx) / self.sx
        d.edge_attr = (d.edge_attr - self.me) / self.se
        return d

    def state(self):
        return {k: getattr(self, k) for k in ("mx", "sx", "me", "se")}


@torch.no_grad()
def embed_all(enc, cells, norm, setting, device, bs=128):
    from torch_geometric.data import Batch

    enc.eval()
    rng = np.random.default_rng(0)
    out = []
    for i in range(0, len(cells), bs):
        b = Batch.from_data_list([norm(make_view(c, rng, {"inputs": norm.vcfg["inputs"]}, setting)) for c in cells[i:i + bs]]).to(device)
        b.mask = None
        out.append(enc.embed(b).cpu())
    return torch.cat(out).numpy()


def density_weights(h, k, alpha):
    from sklearn.neighbors import NearestNeighbors

    if alpha == 0:
        return np.full(len(h), 1 / len(h))
    z = (h - h.mean(0)) / (h.std(0) + 1e-6)
    d = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z)[0][:, -1]
    w = np.maximum(d, 1e-6) ** alpha
    return w / w.sum()


def probe(h_tr, y_tr, h_va, y_va):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(h_tr)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1).fit(sc.transform(h_tr), y_tr)
    return float(balanced_accuracy_score(y_va, m.predict(sc.transform(h_va))))


def main(argv=None):
    from rich.console import Console
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
    from torch_geometric.data import Batch

    ap = C.parser(__doc__, ROOT / "configs/learn/ssl.yaml")
    args = ap.parse_args(argv)
    cfg = C.resolve(args)
    con = Console()
    if args.dry_run:
        import yaml

        con.print(yaml.safe_dump(cfg, sort_keys=False))
        return
    seed_everything(cfg["run"]["seed"])
    device = pick_device(cfg["run"]["device"])
    d, v, m, L, t = cfg["data"], cfg["views"], cfg["model"], cfg["loss"], cfg["train"]

    with con.status("[bold]loading cells..."):
        cells = torch.load(ROOT / d["dataset"] / "cells.pt", weights_only=False)
    ids = np.array([c["cell_id"] for c in cells])
    sp = json.loads((ROOT / d["holdout_split"]).read_text())
    held = set(sp["val"]) | set(sp["test"])
    train_idx = np.flatnonzero(~np.isin(ids, list(held)))
    tr_cells = [cells[i] for i in train_idx]
    # monitoring probe: frozen-split train cells -> val cells (labels read for monitoring only)
    pos = {c: i for i, c in enumerate(ids)}
    mon_tr = [pos[c] for c in sp["train"] if c in pos]
    mon_va = [pos[c] for c in sp["val"] if c in pos]
    y_all = np.array([c["y"] for c in cells])

    norm = Normaliser(tr_cells, d["clean_setting"], seed=cfg["run"]["seed"], vcfg=v)
    feats = node_features(v.get("inputs", "mito"))
    enc = SSLEncoder(len(feats), 4, m["emb_dim"], m["hidden"], m["dropout"], m["cell_pool"], m["pieces"], m["use_coords"])
    proj = Projector(enc.out_dim, m["projector_dim"])
    dec = Decoder(m["hidden"], len(feats)) if L.get("recon_weight", 0) > 0 else None
    mods = torch.nn.ModuleList([x for x in (enc, proj, dec) if x is not None]).to(device)
    n_par = sum(p.numel() for p in enc.parameters())

    out = run_dir(cfg, "ssl")
    log = Logger(out, cfg)
    con.print(f"[bold]SSL[/] GINE encoder {n_par / 1e3:.0f}k params | {len(cells)} cells, {len(tr_cells)} trained on "
              f"({len(held)} frozen val/test held out) | views: k {v['settings'] or 'all'}, {v['removal_mode']} {v['node_removal']}, "
              f"mask {v['feature_mask']} | inputs {v.get('inputs', 'mito')} ({len(feats)} node features) | device {device}\nrun {out}")

    # random-network baseline: the same encoder before any training
    h0 = embed_all(enc.to(device), cells, norm, d["clean_setting"], device)
    np.savez(out / "embeddings_init.npz", emb=h0, cell_id=ids, y=y_all)
    weights = np.full(len(tr_cells), 1 / len(tr_cells))

    opt = torch.optim.AdamW(mods.parameters(), lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))), weight_decay=t["weight_decay"])
    sched = make_scheduler(opt, t)
    clip = GradClipper(t.get("grad_clip"), t.get("grad_clip_factor", 2.0))
    rng = np.random.default_rng(cfg["run"]["seed"])
    bs, history = t["batch_size"], []
    cols = [SpinnerColumn("dots"), TextColumn("[bold]SSL"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TextColumn("{task.fields[info]}"), TimeElapsedColumn(), TimeRemainingColumn()]
    with Progress(*cols) as prog:
        task = prog.add_task("ssl", total=t["epochs"], info="")
        for epoch in range(1, t["epochs"] + 1):
            t0 = time.perf_counter()
            mods.train()
            if cfg["sampling"]["density_alpha"] and (epoch - 1) % cfg["sampling"]["refresh_every"] == 0 and epoch > 1:
                h = embed_all(enc, tr_cells, norm, d["clean_setting"], device)
                weights = density_weights(h, cfg["sampling"]["density_k"], cfg["sampling"]["density_alpha"])
                mods.train()
            draw = rng.choice(len(tr_cells), cfg["sampling"]["cells_per_epoch"], replace=True, p=weights)
            agg = {}
            for i in range(0, len(draw) - bs + 1, bs):
                pair = [Batch.from_data_list([norm(make_view(tr_cells[j], rng, v)) for j in draw[i:i + bs]]).to(device)
                        for _ in range(2)]
                (h1, n1), (h2, n2) = enc(pair[0]), enc(pair[1])
                terms = vicreg(proj(h1), proj(h2), L["lam"], L["mu"], L["nu"])
                loss = terms["loss"]
                if dec is not None:
                    rec = sum(masked_reconstruction(dec(n[b.mask]), b.x_target[b.mask]) for n, b in ((n1, pair[0]), (n2, pair[1]))) / 2
                    loss = loss + L["recon_weight"] * rec
                    terms["reconstruction"] = rec
                opt.zero_grad(set_to_none=True)
                loss.backward()
                clip(mods.parameters())
                opt.step()
                for k, x in {**terms, "total": loss}.items():
                    agg.setdefault(k, []).append(float(x.detach()))
            if sched is not None:
                sched.step()
            rec_ = {f"loss/{k}": float(np.mean(x)) for k, x in agg.items()}
            rec_.update(clip.epoch_stats())
            rec_["lr"], rec_["epoch_seconds"] = opt.param_groups[0]["lr"], time.perf_counter() - t0
            rec_["sampling/max_weight_ratio"] = float(weights.max() * len(weights))
            if epoch % cfg["eval"]["monitor_every"] == 0 or epoch == 1 or epoch == t["epochs"]:
                sub = mon_tr + mon_va
                h = embed_all(enc, [cells[i] for i in sub], norm, d["clean_setting"], device)
                rec_["monitor/effective_rank"] = effective_rank(torch.as_tensor(h))
                rec_["monitor/mean_dim_std"] = float(h.std(0).mean())
                rec_["monitor/dead_dims"] = int((h.std(0) < 1e-3).sum())
                rec_["monitor/val_probe_bacc"] = probe(h[:len(mon_tr)], y_all[mon_tr], h[len(mon_tr):], y_all[mon_va])
            log.scalars(rec_, epoch)
            history.append({"epoch": epoch, **rec_})
            info = f"loss {rec_['loss/total']:.2f} inv {rec_['loss/invariance']:.3f} var {rec_['loss/variance']:.3f}"
            if "monitor/effective_rank" in rec_:
                info += f" | rank {rec_['monitor/effective_rank']:.1f} probe {rec_['monitor/val_probe_bacc']:.3f}"
            prog.update(task, advance=1, info=info)

    torch.save({"encoder": enc.state_dict(), "normaliser": norm.state(), "config": cfg, "node_features": feats}, out / "encoder.pt")
    h = embed_all(enc, cells, norm, d["clean_setting"], device)
    np.savez(out / "embeddings.npz", emb=h, cell_id=ids, y=y_all)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    save_json({"cells": len(cells), "trained_on": len(tr_cells), "params": n_par, "epochs": t["epochs"],
               "final": {k: v for k, v in history[-1].items() if k.startswith(("monitor", "loss"))}}, out / "metrics.json")
    log.close()
    con.print(f"[green]done[/] {out}  ·  next: .lbp/bin/python scripts/eval_ssl.py {out.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    main()
