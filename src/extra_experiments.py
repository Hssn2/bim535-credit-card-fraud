"""Hakem eleştirilerine yanıt olarak eklenen kontrol deneyleri ve analizler.

1. Sızıntılı düzen: SMOTE tüm veriye uygulanır, sonra %80/%20 bölünür (Ileberi vd. 2021'deki akış).
2. Sığ ağaçlar: Leevy vd. 2023'teki ayarlar (RF derinlik 4, XGBoost derinlik 1, dengeleme yok) bu çalışmanın düzeninde.
3. Tohum değişkenliği: en iyi RF/XGBoost hatları 5 farklı tohumla yeniden eğitilir, test PR-AUC ve F1 aralığı.
4. Analizler: McNemar (RF–XGBoost), zamanca yakın sahte komşular, üç modelin kaçırdığı işlemler.

Çıktılar: outputs/tables/extra_*.csv ve extra_analysis.json
Çalıştırma: python -m src.extra_experiments [--skip-seeds]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .data import load_split
from .evaluate import best_threshold, cv_oof, scores
from .data import make_preprocessor
from .models import make_pipeline

T = C.TABLE_DIR
BEST = json.load(open(T / "tuning_best.json"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tuned_pipeline(name, strategy=None, seed=None):
    b = BEST[name]
    clf = dict(b["clf_params"])
    if name in ("RF", "XGB"):
        clf["device"] = "cpu"
    pipe = make_pipeline(name, strategy or b["strategy"], clf, b["sampler_params"], y_train=Y_TR)
    if seed is not None:
        pipe.set_params(clf__random_state=seed)
        if "sampler" in pipe.named_steps:
            pipe.set_params(sampler__random_state=seed)
    return pipe


# ------------------------------------------------------------------ 1. sızıntılı düzen
def leakage():
    X = pd.concat([X_TR, X_TE])
    y = pd.concat([Y_TR, Y_TE])
    Xs, ys = SMOTE(random_state=C.SEED).fit_resample(X, y)
    xtr, xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=C.SEED)
    rows = []
    for name in ("LR", "RF", "XGB"):
        t0 = time.perf_counter()
        m = tuned_pipeline(name, strategy="none").fit(xtr, ytr)
        p = m.predict_proba(xte)[:, 1]
        s = scores(yte, p, 0.5)
        rows.append({"model": name, "n_test": len(yte), "n_test_fraud": int(yte.sum()), "threshold": 0.5,
                     **s, "fit_seconds": time.perf_counter() - t0})
        log(f"sızıntı {name}: F1 {s['f1']:.4f} PR-AUC {s['pr_auc']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(T / "extra_leakage.csv", index=False)
    return df


# ------------------------------------------------------------------ 2. sığ ağaçlar (Leevy ayarları)
def shallow():
    models = {
        "RF_d4": RandomForestClassifier(n_estimators=100, max_depth=4, n_jobs=-1, random_state=C.SEED),
        # base_score=0.5: XGBoost 3.x otomatik başlangıç değeri derinlik-1 ağaçlarda bozuluyor
        # (tüm olasılıklar ~1e-39); Leevy vd.nin kullandığı eski sürümlerde varsayılan 0,5 idi.
        "XGB_d1": XGBClassifier(max_depth=1, base_score=0.5, tree_method="hist", device="cpu", n_jobs=-1,
                                eval_metric="aucpr", random_state=C.SEED),
    }
    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        oof, folds, _ = cv_oof(pipe, X_TR, Y_TR)
        thr, oof_f1 = best_threshold(Y_TR.values, oof)
        p = clone(pipe).fit(X_TR, Y_TR).predict_proba(X_TE)[:, 1]
        s = scores(Y_TE, p, thr)
        pred = p >= thr
        rows.append({"model": name, "cv_pr_auc": folds["pr_auc"].mean(), "cv_pr_auc_std": folds["pr_auc"].std(),
                     "threshold": thr, "oof_f1": oof_f1, **s,
                     "tp": int((pred & (Y_TE.values == 1)).sum()), "fp": int((pred & (Y_TE.values == 0)).sum())})
        log(f"sığ {name}: CV PR-AUC {rows[-1]['cv_pr_auc']:.4f} test F1 {s['f1']:.4f} PR-AUC {s['pr_auc']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(T / "extra_shallow.csv", index=False)
    return df


# ------------------------------------------------------------------ 3. tohum değişkenliği
def seeds(seed_list=(1, 2, 3, 4, 5)):
    rows = []
    for name in ("RF", "XGB"):
        thr = BEST[name]["threshold"]
        for s_ in seed_list:
            t0 = time.perf_counter()
            p = tuned_pipeline(name, seed=s_).fit(X_TR, Y_TR).predict_proba(X_TE)[:, 1]
            s = scores(Y_TE, p, thr)
            pred = p >= thr
            rows.append({"model": name, "seed": s_, "threshold": thr, **s,
                         "tp": int((pred & (Y_TE.values == 1)).sum()), "fp": int((pred & (Y_TE.values == 0)).sum()),
                         "fit_seconds": time.perf_counter() - t0})
            log(f"tohum {name} {s_}: PR-AUC {s['pr_auc']:.4f} F1 {s['f1']:.4f} TP {rows[-1]['tp']} FP {rows[-1]['fp']}")
    df = pd.DataFrame(rows)
    df.to_csv(T / "extra_seeds.csv", index=False)
    return df


# ------------------------------------------------------------------ 4. analizler
def analysis():
    pred = pd.read_csv(T / "test_predictions.csv", index_col=0)
    y = pred["y"].values
    hit = {m: pred[m].values >= BEST[m]["threshold"] for m in ("LR", "RF", "XGB")}
    out = {}
    # McNemar (kesin): RF ve XGBoost kararlarının ayrıştığı işlemler
    rf_ok, xgb_ok = hit["RF"] == (y == 1), hit["XGB"] == (y == 1)
    b, c = int((rf_ok & ~xgb_ok).sum()), int((~rf_ok & xgb_ok).sum())
    out["mcnemar_rf_correct_xgb_wrong"] = b
    out["mcnemar_xgb_correct_rf_wrong"] = c
    out["mcnemar_exact_p"] = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    # XGBoost: OOF F1 platosu boyunca testteki FP/TP aralığı
    oof = np.load(C.MODEL_DIR / "XGB_oof.npy")
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(Y_TR.values, oof)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    f1 = f1[:-1]
    plateau = th[f1 >= f1.max() - 0.01]
    out["xgb_plateau_thr_min"], out["xgb_plateau_thr_max"] = float(plateau.min()), float(plateau.max())
    grid = np.linspace(plateau.min(), plateau.max(), 60)
    fps = [int(((pred["XGB"].values >= g) & (y == 0)).sum()) for g in grid]
    tps = [int(((pred["XGB"].values >= g) & (y == 1)).sum()) for g in grid]
    out["xgb_plateau_test_fp_range"] = [min(fps), max(fps)]
    out["xgb_plateau_test_tp_range"] = [min(tps), max(tps)]
    # Zamanca yakın sahte komşu (60 sn) — rastgele bölmenin yarattığı bağımlılık
    tr_fraud_t = np.sort(X_TR.loc[Y_TR == 1, "Time"].values)

    def has_near(t, w=60):
        i = np.searchsorted(tr_fraud_t, t)
        cand = tr_fraud_t[max(i - 1, 0):i + 1]
        return bool(len(cand)) and np.abs(cand - t).min() <= w

    te_fraud = X_TE.loc[Y_TE == 1, "Time"].values
    out["test_fraud_with_train_fraud_within_60s"] = int(sum(has_near(t) for t in te_fraud))
    out["test_fraud_n"] = int(len(te_fraud))
    te_norm = X_TE.loc[Y_TE == 0, "Time"].sample(5000, random_state=C.SEED).values
    out["test_normal_share_within_60s"] = float(np.mean([has_near(t) for t in te_norm]))
    # Üç modelin de kaçırdığı sahte işlemler
    fraud = y == 1
    missed = fraud & ~hit["LR"] & ~hit["RF"] & ~hit["XGB"]
    caught = fraud & hit["LR"] & hit["RF"] & hit["XGB"]
    Xf = X_TE.loc[pred.index]
    out["missed_all_n"], out["caught_all_n"] = int(missed.sum()), int(caught.sum())
    for k, mask in (("missed", missed), ("caught", caught)):
        out[f"{k}_amount_median"] = float(Xf.loc[mask, "Amount"].median())
        out[f"{k}_v14_median"] = float(Xf.loc[mask, "V14"].median())
        out[f"{k}_xgb_prob_median"] = float(pred.loc[mask, "XGB"].median())
    out["normal_v14_median"] = float(Xf.loc[y == 0, "V14"].median())
    out["missed_xgb_prob_max"] = float(pred.loc[missed, "XGB"].max())
    out["missed_xgb_prob_below_0_1"] = int((pred.loc[missed, "XGB"] < 0.1).sum())
    json.dump(out, open(T / "extra_analysis.json", "w"), indent=1)
    log(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    X_TR, X_TE, Y_TR, Y_TE = load_split()
    analysis()
    shallow()
    leakage()
    if "--skip-seeds" not in sys.argv:
        seeds()
    log("bitti")
