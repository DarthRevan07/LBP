"""Held-out error analysis shared by every model: confusion matrix, per-stage TP/FP/FN/TN, precision / recall /
specificity / F1, one-vs-rest ROC-AUC and average precision (when probabilities exist), the most frequent
confusions, and a per-cell prediction table (which cells were missed, and as what).

    rep = evaluate(y, pred, STAGES, proba=softmax_probs, cell_ids=ids)
    write(rep, out_dir, prefix="test", logger=log, title="GCN")

Files written per prefix:
    <prefix>_confusion.csv            counts, rows = true stage, columns = predicted stage
    <prefix>_confusion_norm.csv       rows normalised (row i = recall breakdown of true stage i)
    <prefix>_per_class.csv            support, TP, FP, FN, TN, precision, recall, specificity, F1, AUC, AP
    <prefix>_top_confusions.csv       off-diagonal pairs, most frequent first
    <prefix>_predictions.csv          cell_id, true, predicted, correct, confidence, p(<stage>) ...
    <prefix>_confusion.png            counts + row-normalised heatmaps
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score


def evaluate(y, pred, stages, proba=None, cell_ids=None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    k = len(stages)
    cm = confusion_matrix(y, pred, labels=range(k))
    n = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = n - tp - fp - fn
    div = lambda a, b: np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)  # noqa: E731
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    per = pd.DataFrame({"stage": stages, "support": cm.sum(1), "predicted": cm.sum(0), "TP": tp, "FP": fp, "FN": fn,
                        "TN": tn, "precision": prec, "recall": rec, "specificity": spec, "f1": f1})
    summary = {"balanced_accuracy": float(balanced_accuracy_score(y, pred)), "accuracy": float((y == pred).mean()),
               "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
               "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
               "cohen_kappa": float(cohen_kappa_score(y, pred)), "mcc": float(matthews_corrcoef(y, pred)), "n": int(n)}

    pred_df = pd.DataFrame({"true": [stages[i] for i in y], "predicted": [stages[i] for i in pred], "correct": y == pred})
    if cell_ids is not None:
        pred_df.insert(0, "cell_id", np.asarray(cell_ids))
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        auc, ap = np.full(k, np.nan), np.full(k, np.nan)
        for c in range(k):
            pos = y == c
            if 0 < pos.sum() < len(y):
                auc[c] = roc_auc_score(pos, proba[:, c])
                ap[c] = average_precision_score(pos, proba[:, c])
        per["roc_auc"], per["avg_precision"] = auc, ap
        summary["macro_roc_auc"] = float(np.nanmean(auc))
        summary["macro_avg_precision"] = float(np.nanmean(ap))
        pred_df["confidence"] = proba.max(1)
        pred_df["p_true"] = proba[np.arange(len(y)), y]
        for c, s in enumerate(stages):
            pred_df[f"p_{s}"] = proba[:, c]
        # overconfident mistakes first: these are the cells worth looking at
        summary["mean_confidence_correct"] = float(pred_df.confidence[pred_df.correct].mean())
        summary["mean_confidence_wrong"] = float(pred_df.confidence[~pred_df.correct].mean()) if (~pred_df.correct).any() else float("nan")

    off = [(stages[i], stages[j], int(cm[i, j]), cm[i, j] / max(cm[i].sum(), 1)) for i in range(k) for j in range(k) if i != j and cm[i, j]]
    top = pd.DataFrame(off, columns=["true", "predicted", "count", "share_of_true"]).sort_values("count", ascending=False)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    return {"summary": summary, "per_class": per, "confusion": cm, "confusion_norm": norm, "top_confusions": top,
            "predictions": pred_df, "stages": list(stages)}


def plot_confusion(rep: dict, title: str = ""):
    import matplotlib.pyplot as plt

    st, cm, norm = rep["stages"], rep["confusion"], rep["confusion_norm"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, M, name, fmt in ((axes[0], cm, "counts", "d"), (axes[1], norm, "row-normalised (recall)", ".2f")):
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(st)):
            for j in range(len(st)):
                ax.text(j, i, format(M[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(st)), st, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(st)), st, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8)
    s = rep["summary"]
    fig.suptitle(f"{title}  ·  bacc {s['balanced_accuracy']:.3f}  ·  macro-F1 {s['macro_f1']:.3f}  ·  n {s['n']}", fontsize=11)
    return fig


def write(rep: dict, out: Path, prefix: str = "test", logger=None, title: str = "", step: int = 0) -> dict:
    """Save every table + the figure; log figure and per-class scalars. Returns a JSON-able dict for metrics.json."""
    import matplotlib.pyplot as plt

    out = Path(out)
    st = rep["stages"]
    pd.DataFrame(rep["confusion"], index=st, columns=st).rename_axis("true \\ predicted").to_csv(out / f"{prefix}_confusion.csv")
    pd.DataFrame(rep["confusion_norm"], index=st, columns=st).rename_axis("true \\ predicted").to_csv(out / f"{prefix}_confusion_norm.csv", float_format="%.4f")
    rep["per_class"].to_csv(out / f"{prefix}_per_class.csv", index=False, float_format="%.4f")
    rep["top_confusions"].to_csv(out / f"{prefix}_top_confusions.csv", index=False, float_format="%.4f")
    p = rep["predictions"]
    if "confidence" in p:  # wrong + confident at the top
        p = p.assign(_k=p.correct.astype(int)).sort_values(["_k", "confidence"], ascending=[True, False]).drop(columns="_k")
    p.to_csv(out / f"{prefix}_predictions.csv", index=False, float_format="%.4f")
    fig = plot_confusion(rep, title)
    fig.savefig(out / f"{prefix}_confusion.png", dpi=150)
    if logger is not None:
        logger.figure(f"confusion/{prefix}", fig, step)
        sc = {f"{prefix}/{k}": v for k, v in rep["summary"].items() if k != "n" and np.isfinite(v)}
        for r in rep["per_class"].itertuples():
            for m in ("precision", "recall", "specificity", "f1", "roc_auc"):
                v = getattr(r, m, np.nan)
                if np.isfinite(v):
                    sc[f"{prefix}_per_class/{m}/{r.stage}"] = float(v)
        logger.scalars(sc, step)
    plt.close(fig)
    return {"summary": rep["summary"],
            "per_class": rep["per_class"].replace({np.nan: None}).to_dict("records"),
            "confusion": rep["confusion"].tolist(), "stages": st,
            "top_confusions": rep["top_confusions"].head(10).to_dict("records")}


def print_report(rep: dict, console, title: str = ""):
    from rich.table import Table

    st, cm = rep["stages"], rep["confusion"]
    t = Table(title=f"{title} confusion (rows = true)")
    t.add_column("true \\ pred")
    for s in st:
        t.add_column(s, justify="right")
    t.add_column("recall", justify="right")
    for i, s in enumerate(st):
        t.add_row(s, *[f"[bold]{v}[/]" if i == j else (str(v) if v else "[dim]·[/]") for j, v in enumerate(cm[i])],
                  f"{rep['per_class'].recall[i]:.2f}")
    t.add_row("precision", *[f"{v:.2f}" for v in rep["per_class"].precision.fillna(0)], "")
    console.print(t)
    if len(rep["top_confusions"]):
        console.print("most frequent mistakes: " + "; ".join(
            f"{r.true}→{r.predicted} {r.count} ({r.share_of_true:.0%})" for r in rep["top_confusions"].head(4).itertuples()))
