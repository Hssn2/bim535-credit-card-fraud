"""Taban deney matrisi: 3 model × 4 dengesizlik stratejisi, varsayılan
hiperparametreler, eğitim setinde 5 katlı stratified CV.

Çalıştırma:  python -m src.baseline              (üç model)
             python -m src.baseline --model RF   (yalnızca RF; diğer satırlar korunur)
Çıktılar:    outputs/tables/baseline_folds.csv   (her kat ayrı)
             outputs/tables/baseline_summary.csv (ortalama ± std, süre)
             outputs/models/baseline_oof.npz     (kat dışı olasılıklar)
"""
import argparse

import numpy as np
import pandas as pd

from . import config as C
from .data import load_split
from .evaluate import cv_oof
from .models import make_pipeline, xgb_device

FOLDS_CSV = C.TABLE_DIR / "baseline_folds.csv"
SUMMARY_CSV = C.TABLE_DIR / "baseline_summary.csv"
OOF_NPZ = C.MODEL_DIR / "baseline_oof.npz"


def run(models=("LR", "RF", "XGB"), strategies=tuple(C.STRATEGIES), verbose=True):
    X_train, X_test, y_train, y_test = load_split()
    if verbose:
        print(f"Eğitim: {len(y_train)} satır, {int(y_train.sum())} sahtekarlık | "
              f"XGBoost cihazı: {xgb_device()}", flush=True)
    fold_rows, summary_rows, oof = [], [], {}
    for name in models:
        for strategy in strategies:
            pipe = make_pipeline(name, strategy, y_train=y_train)
            p, folds, fit_s = cv_oof(pipe, X_train, y_train)
            oof[f"{name}__{strategy}"] = p
            folds.insert(0, "strategy", strategy)
            folds.insert(0, "model", name)
            fold_rows.append(folds)
            means = folds.drop(columns=["model", "strategy", "fold"]).agg(["mean", "std"])
            row = {"model": name, "strategy": strategy, "fit_seconds": round(fit_s, 2)}
            for m in means.columns:
                row[m] = means.loc["mean", m]
                row[f"{m}_std"] = means.loc["std", m]
            summary_rows.append(row)
            if verbose:
                print(f"{name:>3} | {strategy:<12} PR-AUC {row['pr_auc']:.4f} ± "
                      f"{row['pr_auc_std']:.4f}  F1 {row['f1']:.4f}  "
                      f"süre {fit_s:.1f}s/kat", flush=True)
    folds_df = pd.concat(fold_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    if set(models) != {"LR", "RF", "XGB"} and SUMMARY_CSV.exists():
        # Yalnızca istenen modellerin satırlarını değiştir.
        old_s, old_f = pd.read_csv(SUMMARY_CSV), pd.read_csv(FOLDS_CSV)
        summary_df = pd.concat([old_s[~old_s.model.isin(models)], summary_df])
        folds_df = pd.concat([old_f[~old_f.model.isin(models)], folds_df])
        order = {m: i for i, m in enumerate(["LR", "RF", "XGB"])}
        sorder = {st: i for i, st in enumerate(C.STRATEGIES)}
        key = lambda d: d.assign(_m=d.model.map(order), _s=d.strategy.map(sorder))
        summary_df = key(summary_df).sort_values(["_m", "_s"]).drop(columns=["_m", "_s"])
        folds_df = key(folds_df).sort_values(["_m", "_s", "fold"]).drop(columns=["_m", "_s"])
        if OOF_NPZ.exists():
            old = dict(np.load(OOF_NPZ))
            old.pop("y", None)
            old.update(oof)
            oof = old
    folds_df.to_csv(FOLDS_CSV, index=False)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    np.savez_compressed(OOF_NPZ, y=y_train.values, **oof)
    return summary_df, folds_df


def load_or_run():
    if SUMMARY_CSV.exists() and FOLDS_CSV.exists():
        return pd.read_csv(SUMMARY_CSV), pd.read_csv(FOLDS_CSV)
    return run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["LR", "RF", "XGB"], action="append")
    args = ap.parse_args()
    run(models=tuple(args.model or ["LR", "RF", "XGB"]), verbose=True)
