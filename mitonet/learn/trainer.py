"""One training loop for every neural model (MLP on heuristic features, GCN / GAT on graphs).

Batches are anything with `.to(device)` and a `.y` (PyG Batch) or a (x, y) tuple. A rich spinner shows the
epoch, losses, validation score and time; every epoch is logged to TensorBoard / wandb. Early stopping on
validation balanced accuracy keeps the best weights.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score


def make_optimizer(params, t: dict):
    name = t.get("optimizer", "adamw").lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=t["lr"], momentum=t.get("momentum", 0.9), nesterov=t.get("nesterov", True),
                               weight_decay=t.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(params, lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))),
                                weight_decay=t.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))),
                                 weight_decay=t.get("weight_decay", 1e-4))
    raise ValueError(f"unknown optimizer {name}")


def make_scheduler(opt, t: dict):
    name = t.get("scheduler", "cosine")
    if name in (None, "none"):
        return None
    warm = int(t.get("warmup_epochs", 0) or 0)
    if name == "cosine":
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(t["epochs"] - warm, 1), eta_min=t["lr"] * 0.01)
        if not warm:
            return cos
        ramp = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, total_iters=warm)
        return torch.optim.lr_scheduler.SequentialLR(opt, [ramp, cos], milestones=[warm])
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=t.get("patience", 20) // 3)
    raise ValueError(f"unknown scheduler {name}")


def _unpack(batch, device):
    if isinstance(batch, (tuple, list)):
        x, y = batch
        return x.to(device), y.to(device)
    batch = batch.to(device)
    return batch, batch.y


@torch.no_grad()
def predict(model, loader, device, embed: bool = False):
    model.eval()
    logits, ys, embs = [], [], []
    for batch in loader:
        inp, y = _unpack(batch, device)
        logits.append(model(inp).float().cpu())
        ys.append(y.cpu())
        if embed:
            embs.append(model.embed(inp).float().cpu())
    out = {"logits": torch.cat(logits), "y": torch.cat(ys).numpy()}
    out["pred"] = out["logits"].argmax(1).numpy()
    if embed:
        out["emb"] = torch.cat(embs).numpy()
    return out


def scores(y, pred) -> dict:
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}


class GradClipper:
    """grad_clip: null (off) | number (fixed max norm) | "auto" (clip only spikes: max norm = factor x the running
    median of the last `window` pre-clip norms, so ordinary steps are untouched). Tracks norms for logging."""

    def __init__(self, spec, factor: float = 2.0, window: int = 100):
        self.spec, self.factor, self.window, self.hist = spec, factor, window, []
        self.epoch_norms, self.epoch_clipped = [], 0

    def __call__(self, params) -> float:
        params = [p for p in params if p.grad is not None]
        if self.spec in (None, False, 0, "none", "null"):
            norm = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))
            limit = None
        elif self.spec == "auto":
            norm = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))
            limit = self.factor * float(np.median(self.hist)) if len(self.hist) >= 10 else None
            if limit is not None and norm > limit:
                torch.nn.utils.clip_grad_norm_(params, limit)
            self.hist = (self.hist + [norm])[-self.window:]
        else:
            limit = float(self.spec)
            norm = float(torch.nn.utils.clip_grad_norm_(params, limit))
        self.epoch_norms.append(norm)
        self.epoch_clipped += int(limit is not None and norm > limit)
        return norm

    def epoch_stats(self) -> dict:
        n = max(len(self.epoch_norms), 1)
        out = {"grad_norm/median": float(np.median(self.epoch_norms)) if self.epoch_norms else 0.0,
               "grad_norm/max": float(max(self.epoch_norms, default=0.0)), "grad_norm/clipped_fraction": self.epoch_clipped / n}
        self.epoch_norms, self.epoch_clipped = [], 0
        return out


def fit(model, loaders: dict, cfg: dict, device, logger, class_weights: torch.Tensor | None = None,
        augment=None, title: str = "train") -> dict:
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    t = cfg["train"]
    model.to(device)
    opt = make_optimizer(model.parameters(), t)
    sched = make_scheduler(opt, t)
    cw = class_weights.to(device) if class_weights is not None else None
    best, best_state, bad = -np.inf, None, 0
    patience = t.get("patience", 30)
    history = []
    clip = GradClipper(t.get("grad_clip"), t.get("grad_clip_factor", 2.0))

    cols = [SpinnerColumn("dots"), TextColumn(f"[bold]{title}"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TextColumn("{task.fields[info]}"), TimeElapsedColumn(), TimeRemainingColumn()]
    with Progress(*cols, transient=False) as prog:
        task = prog.add_task(title, total=t["epochs"], info="")
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            t0, tot, n = time.perf_counter(), 0.0, 0
            for batch in loaders["train"]:
                if augment is not None:
                    batch = augment(batch)
                inp, y = _unpack(batch, device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inp), y, weight=cw, label_smoothing=t.get("label_smoothing", 0.0))
                loss.backward()
                clip(model.parameters())
                opt.step()
                tot += float(loss.detach()) * len(y)
                n += len(y)
            tr = predict(model, loaders["train"], device)
            va = predict(model, loaders["val"], device)
            va_loss = float(F.cross_entropy(va["logits"], torch.as_tensor(va["y"]), weight=cw.cpu() if cw is not None else None))
            rec = {"loss/train": tot / max(n, 1), "loss/val": va_loss,
                   **{f"{k}/train": v for k, v in scores(tr["y"], tr["pred"]).items()},
                   **{f"{k}/val": v for k, v in scores(va["y"], va["pred"]).items()},
                   **clip.epoch_stats(), "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.perf_counter() - t0}
            logger.scalars(rec, epoch)
            history.append({"epoch": epoch, **rec})
            score = rec["balanced_accuracy/val"]
            if sched is not None:
                sched.step(score) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()
            if score > best:
                best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            prog.update(task, advance=1, info=f"loss {rec['loss/train']:.3f} | val bacc {score:.3f} (best {best:.3f})")
            out = getattr(logger, "out", None)
            if out is not None:  # read by scripts/status.py
                import json

                (out / "progress.json").write_text(json.dumps({
                    "title": title, "epoch": epoch, "epochs": t["epochs"], "best_val": best, "val": score,
                    "train": rec["balanced_accuracy/train"], "best_train": max(h["balanced_accuracy/train"] for h in history),
                    "loss": rec["loss/train"], "epoch_seconds": rec["epoch_seconds"], "patience_left": patience - bad,
                    "updated": time.time()}))
            if bad >= patience:
                prog.update(task, info=f"early stop at {epoch}: best val bacc {best:.3f}")
                break
    model.load_state_dict(best_state)
    return {"best_val_balanced_accuracy": best, "epochs_run": epoch, "history": history}
