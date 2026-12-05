"""Metrikler, çapraz doğrulama, eşik seçimi ve bootstrap güven aralıkları."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from . import config as C

METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1", "mcc"]
METRIC_NAMES = {
    "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision",
    "recall": "Recall", "f1": "F1", "mcc": "MCC",
}


def scores(y, proba, threshold=0.5) -> dict:
    y = np.asarray(y)
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
    }


def cv_oof(model, X, y, n_folds=C.N_FOLDS, seed=C.SEED):
    """Stratified k-katlı CV. Kat dışı (OOF) olasılıkları, kat skorlarını ve
    ortalama eğitim süresini döndürür."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    rows, fit_times = [], []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        m = clone(model)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y.iloc[tr])
        fit_times.append(time.perf_counter() - t0)
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        rows.append({"fold": fold, **scores(y.iloc[va], p)})
    return oof, pd.DataFrame(rows), float(np.mean(fit_times))


def best_threshold(y, proba):
    """F1'i en yüksek yapan eşik."""
    prec, rec, thr = precision_recall_curve(y, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def bootstrap_ci(y, proba, threshold=0.5, n=1000, seed=C.SEED, alpha=0.05):
    """Test seti üzerinde metriklerin bootstrap %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        out.append(scores(y[idx], proba[idx], threshold))
    df = pd.DataFrame(out)
    lo, hi = df.quantile(alpha / 2), df.quantile(1 - alpha / 2)
    return pd.DataFrame({"low": lo, "high": hi})


def paired_bootstrap_diff(y, probas: dict, pairs, n=1000, seed=C.SEED, alpha=0.05):
    """Aynı bootstrap örneklemlerinde model çiftleri arasındaki PR-AUC farkı.

    probas: {model: olasılık dizisi}, pairs: [(a, b), ...] → fark a − b.
    Döner: her çift için ortalama fark, %95 aralık ve farkın ≤ 0 çıktığı oran.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    diffs = {p: [] for p in pairs}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        ap = {m: average_precision_score(y[idx], np.asarray(p)[idx]) for m, p in probas.items()}
        for a, b in pairs:
            diffs[(a, b)].append(ap[a] - ap[b])
    rows = []
    for (a, b), d in diffs.items():
        d = np.array(d)
        rows.append({"a": a, "b": b, "diff_mean": d.mean(),
                     "low": np.percentile(d, 100 * alpha / 2),
                     "high": np.percentile(d, 100 * (1 - alpha / 2)),
                     "p_le_0": float((d <= 0).mean())})
    return pd.DataFrame(rows)
