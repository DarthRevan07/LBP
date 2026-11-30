"""Run configuration: a YAML file, overridden by `--set section.key=value` and by named CLI flags."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


def load(path: str | Path) -> dict:
    return yaml.safe_load(open(path))


def set_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def apply_overrides(cfg: dict, sets: list[str] | None) -> dict:
    """['train.lr=0.01', 'model.layers=3'] -> values parsed as YAML (numbers, bools, lists)."""
    cfg = copy.deepcopy(cfg)
    for s in sets or []:
        k, _, v = s.partition("=")
        set_path(cfg, k.strip(), yaml.safe_load(v))
    return cfg


# named flags -> config paths, shared by every training script
COMMON_FLAGS = {
    "epochs": ("train.epochs", int), "lr": ("train.lr", float), "batch_size": ("train.batch_size", int),
    "optimizer": ("train.optimizer", str), "momentum": ("train.momentum", float),
    "weight_decay": ("train.weight_decay", float), "dropout": ("model.dropout", float),
    "layers": ("model.layers", int), "hidden": ("model.hidden", int), "device": ("run.device", str),
    "seed": ("run.seed", int), "name": ("run.name", str), "dataset": ("data.dataset", str),
}


def parser(description: str, default_config: Path) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(default_config), help="YAML run configuration")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any config entry, e.g. --set model.heads=4 train.scheduler=none")
    for flag, (path, typ) in COMMON_FLAGS.items():
        ap.add_argument(f"--{flag.replace('_', '-')}", type=typ, default=None, help=f"overrides {path}")
    ap.add_argument("--wandb", action="store_true", help="also log to Weights & Biases (needs `pip install wandb`)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    return ap


def resolve(args) -> dict:
    cfg = apply_overrides(load(args.config), args.set)
    for flag, (path, _) in COMMON_FLAGS.items():
        v = getattr(args, flag)
        if v is not None:
            set_path(cfg, path, v)
    if args.wandb:
        set_path(cfg, "log.wandb", True)
    return cfg
