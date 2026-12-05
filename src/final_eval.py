"""Test seti değerlendirmesi (tek seferlik).

src.tuning ile kaydedilen son modeller (outputs/models/<M>_final.joblib) test
setinde bir kez çalıştırılır. Her model için iki eşik raporlanır:
varsayılan 0,5 ve eğitimdeki OOF tahminlerden seçilen F1-en iyi eşik.
Metriklerin %95 güven aralıkları 1.000 bootstrap ile hesaplanır.

Çalıştırma:  python -m src.final_eval
Çıktılar:    outputs/tables/test_predictions.csv  (y + her modelin olasılığı)
             outputs/tables/test_metrics.csv      (nokta tahmin + %95 GA)
"""
import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import load_split
from .evaluate import METRICS, bootstrap_ci, scores
from .tuning import BEST_JSON

MODELS = ["LR", "RF", "XGB"]
PRED_CSV = C.TABLE_DIR / "test_predictions.csv"
METRIC_CSV = C.TABLE_DIR / "test_metrics.csv"


def load_model(name):
    m = joblib.load(C.MODEL_DIR / f"{name}_final.joblib")
    clf = m.named_steps["clf"]
    if name in ("XGB", "RF") and hasattr(clf, "set_params"):
        clf.set_params(device="cpu")  # GPU'da eğitilmiş model CPU'da da tahmin eder
    return m


def predict_test():
    _, X_test, _, y_test = load_split()
    out = pd.DataFrame({"y": y_test.values}, index=X_test.index)
    for name in MODELS:
        out[name] = load_model(name).predict_proba(X_test)[:, 1]
    out.to_csv(PRED_CSV)
    return out


def evaluate(pred, best, n_boot=1000):
    rows = []
    y = pred["y"].values
    for name in MODELS:
        p = pred[name].values
        for kind, thr in (("0,5", 0.5), ("OOF-F1", best[name]["threshold"])):
            point = scores(y, p, thr)
            ci = bootstrap_ci(y, p, thr, n=n_boot)
            row = {"model": name, "threshold_kind": kind, "threshold": thr}
            for m in METRICS:
                row[m] = point[m]
                row[f"{m}_low"] = ci.loc[m, "low"]
                row[f"{m}_high"] = ci.loc[m, "high"]
            pred_lbl = (p >= thr).astype(int)
            row["tp"] = int(((pred_lbl == 1) & (y == 1)).sum())
            row["fp"] = int(((pred_lbl == 1) & (y == 0)).sum())
            row["fn"] = int(((pred_lbl == 0) & (y == 1)).sum())
            row["tn"] = int(((pred_lbl == 0) & (y == 0)).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(METRIC_CSV, index=False)
    return df


def main():
    best = json.loads(BEST_JSON.read_text(encoding="utf-8"))
    pred = predict_test()
    df = evaluate(pred, best)
    cols = ["model", "threshold_kind", "threshold", "pr_auc", "roc_auc", "precision",
            "recall", "f1", "mcc", "tp", "fp", "fn"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
