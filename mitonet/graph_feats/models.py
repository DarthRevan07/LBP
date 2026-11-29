"""Decision tree and MLP on graph-level features, evaluated with FOV-grouped stratified CV.

Classes are very unbalanced (interphase dominates), so both models are trained with balanced class
weights and scored by balanced accuracy and macro-F1. Missing values (cells with an empty graph) are
median-imputed inside each training fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


def _tree(seed):
    return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"),
                                      DecisionTreeClassifier(class_weight="balanced", random_state=seed)),
                        {"decisiontreeclassifier__max_depth": [3, 5, 8, None],
                         "decisiontreeclassifier__min_samples_leaf": [5, 20]},
                        scoring="balanced_accuracy", cv=3)


def _mlp(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=seed))


MODELS = {"tree": _tree, "mlp": _mlp}


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str, n_splits: int = 5, seed: int = 0) -> dict:
    """Out-of-fold predictions and scores. Folds keep whole FOVs together."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = np.full(len(y), -1)
    fold_scores = []
    for tr, te in cv.split(X, y, groups):
        est = clone(MODELS[model](seed))
        if model == "tree":
            est.fit(X[tr], y[tr])  # class_weight="balanced" already
        else:
            est.fit(X[tr], y[tr], mlpclassifier__sample_weight=compute_sample_weight("balanced", y[tr]))
        pred[te] = est.predict(X[te])
        fold_scores.append(balanced_accuracy_score(y[te], pred[te]))
    labels = np.unique(y)
    return {"balanced_accuracy": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "fold_bacc_sd": float(np.std(fold_scores)), "pred": pred,
            "confusion": pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels)}
