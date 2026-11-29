"""Device choice (Apple-silicon MPS / CUDA / CPU), seeding, FOV-grouped splits, run directories, logging."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def pick_device(name: str = "auto") -> torch.device:
    """'auto' -> cuda if present, else mps (Apple silicon GPU), else cpu."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available (needs Apple silicon and a MPS-enabled torch build)")
    return torch.device(name)


def configure_mps():
    # ops PyG uses that MPS lacks fall back to CPU instead of raising
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fov_split(y: np.ndarray, fov: np.ndarray, val: float, test: float, seed: int) -> dict[str, np.ndarray]:
    """Train / val / test indices with whole FOVs in one split, stratified by class as far as FOVs allow."""
    from sklearn.model_selection import StratifiedGroupKFold

    idx = np.arange(len(y))
    k_test = max(2, round(1 / test))
    tr_va, te = next(StratifiedGroupKFold(k_test, shuffle=True, random_state=seed).split(idx, y, fov))
    k_val = max(2, round((1 - test) / val))
    tr, va = next(StratifiedGroupKFold(k_val, shuffle=True, random_state=seed + 1).split(tr_va, y[tr_va], fov[tr_va]))
    return {"train": tr_va[tr], "val": tr_va[va], "test": te}


def run_dir(cfg: dict, kind: str) -> Path:
    name = cfg["run"].get("name") or kind
    base = Path(cfg["run"].get("out", "runs"))
    base = base if base.is_absolute() else Path(__file__).resolve().parents[2] / base  # relative to the repo root
    d = base / kind / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return d


class Logger:
    """TensorBoard always (runs/<kind>/<run>/), wandb when cfg.log.wandb is true."""

    def __init__(self, out: Path, cfg: dict):
        from torch.utils.tensorboard import SummaryWriter

        self.tb = SummaryWriter(str(out))
        self.out = Path(out)
        self.wb = None
        if cfg.get("log", {}).get("wandb"):
            import wandb

            self.wb = wandb.init(project=cfg["log"].get("project", "mitonet"), name=out.name, config=cfg, dir=str(out))
        self.tb.add_text("config", "```\n" + yaml.safe_dump(cfg, sort_keys=False) + "\n```")

    def scalars(self, d: dict, step: int, prefix: str = ""):
        for k, v in d.items():
            self.tb.add_scalar(f"{prefix}{k}", v, step)
        if self.wb:
            self.wb.log({f"{prefix}{k}": v for k, v in d.items()}, step=step)

    def figure(self, tag: str, fig, step: int = 0):
        self.tb.add_figure(tag, fig, step)
        if self.wb:
            import wandb

            self.wb.log({tag: wandb.Image(fig)}, step=step)

    def embedding(self, emb: np.ndarray, labels: list[str], tag: str = "cell_embedding"):
        self.tb.add_embedding(torch.as_tensor(emb), metadata=labels, tag=tag)

    def close(self):
        self.tb.close()
        if self.wb:
            self.wb.finish()


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
