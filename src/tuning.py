"""Optuna ile hiperparametre ayarı.

Her modelde dengesizlik stratejisi de (yok, sınıf ağırlığı, SMOTE) bir
hiperparametre olarak aranır. Rastgele alt örnekleme taban deneylerde her
modelde PR-AUC'yi düşürdüğü için aramaya alınmadı.

Amaç: eğitim setinde 5 katlı stratified CV ortalama PR-AUC (en büyük).
Kötü denemeler ilk katlardan sonra MedianPruner ile erken kesilir.
Kat bölmesi taban deneylerle aynıdır (StratifiedKFold, random_state=42).

Arama bitince her model için:
  1. en iyi ayarla 5 katlı CV tekrar çalışır, kat dışı (OOF) olasılıklar kaydedilir,
  2. OOF tahminlerden F1'i en yüksek yapan eşik seçilir,
  3. model tüm eğitim setinde yeniden eğitilip kaydedilir.
Test seti burada hiç kullanılmaz (04_evaluation).

Çalıştırma:
    python -m src.tuning                      # üç model, varsayılan deneme sayıları
    python -m src.tuning --model XGB          # tek model
    python -m src.tuning --model RF --trials 100 --timeout 7200

Çalışma yarıda kesilirse aynı komut kaldığı yerden devam eder
(denemeler outputs/optuna.db içinde tutulur).
"""
import argparse
import json
import logging
import sys
import time
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from . import config as C
from .data import load_split
from .evaluate import best_threshold, cv_oof
from .models import make_pipeline, xgb_device

N_TRIALS = {"LR": 100, "RF": 100, "XGB": 100}
TUNE_STRATEGIES = ["none", "class_weight", "smote"]
# RF v1 (scikit-learn, CPU) pratik değildi: tek deneme 30 dakikayı aşabiliyordu.
# RF v3: XGBoost'un rastgele orman modu, GPU'da; derin ağaçlarda GPU yavaş kaldı.
# RF v4: aynı arama uzayı, CPU'da (bkz. models.make_classifier).
STUDY_VERSION = {"LR": "v1", "XGB": "v1", "RF": "v4"}

DB_PATH = C.ROOT / "outputs" / "optuna.db"
BEST_JSON = C.TABLE_DIR / "tuning_best.json"
LOG_PATH = C.TABLE_DIR / "tuning_log.txt"

log = logging.getLogger("tuning")


# ---------------------------------------------------------------- arama uzayı
def suggest(trial, name, pos_weight):
    """Bir deneme için (strateji, model parametreleri, örnekleyici parametreleri)."""
    strategy = trial.suggest_categorical("strategy", TUNE_STRATEGIES)
    sampler_params = None
    if strategy == "smote":
        sampler_params = {
            "k_neighbors": trial.suggest_int("smote_k", 3, 10),
            "sampling_strategy": trial.suggest_float("smote_ratio", 0.1, 1.0),
        }

    if name == "LR":
        clf = {
            "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
            "solver": "liblinear",
        }
    elif name == "RF":
        clf = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 8, 24),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.1, 0.6),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.25, 10.0, log=True),
        }
        if strategy == "class_weight":
            clf["scale_pos_weight"] = trial.suggest_float(
                "scale_pos_weight", 1.0, pos_weight, log=True)
    elif name == "XGB":
        clf = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
        }
        if strategy == "class_weight":
            clf["scale_pos_weight"] = trial.suggest_float(
                "scale_pos_weight", 1.0, pos_weight, log=True)
    else:
        raise ValueError(name)
    return strategy, clf, sampler_params


def config_from_params(name, params, pos_weight):
    """Kayıtlı en iyi parametrelerden (strateji, model, örnekleyici) ayarını kurar."""
    return suggest(optuna.trial.FixedTrial(params), name, pos_weight)


# -------------------------------------------------------------------- amaç
def make_objective(name, X, y, pos_weight):
    splits = list(StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True,
                                  random_state=C.SEED).split(X, y))

    def objective(trial):
        strategy, clf, sp = suggest(trial, name, pos_weight)
        pipe = make_pipeline(name, strategy, clf, sp, y_train=y)
        vals, fit_times = [], []
        for i, (tr, va) in enumerate(splits):
            m = clone(pipe)
            t0 = time.perf_counter()
            m.fit(X.iloc[tr], y.iloc[tr])
            fit_times.append(time.perf_counter() - t0)
            p = m.predict_proba(X.iloc[va])[:, 1]
            vals.append(average_precision_score(y.iloc[va], p))
            trial.set_user_attr("fit_seconds", float(np.mean(fit_times)))
            trial.report(float(np.mean(vals)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("pr_auc_std", float(np.std(vals)))
        return float(np.mean(vals))

    return objective


def log_trial(name, total):
    def cb(study, trial):
        done = sum(t.state in (optuna.trial.TrialState.COMPLETE,
                               optuna.trial.TrialState.PRUNED) for t in study.trials)
        try:
            best = f"{study.best_value:.4f}"
        except ValueError:
            best = "-"
        # Budanan denemelerde Optuna son ara değeri (ilk katların ortalaması)
        # saklar; bu değer tam CV ile karşılaştırılamaz.
        pruned = trial.state == optuna.trial.TrialState.PRUNED
        val = "budandı" if pruned or trial.value is None else f"{trial.value:.4f}"
        secs = trial.duration.total_seconds() if trial.duration else 0
        log.info(f"{name} {done:>3}/{total} | PR-AUC {val:<8} | "
                 f"{trial.params.get('strategy', '?'):<12} | en iyi {best} | {secs:.0f} sn")
    return cb


# ------------------------------------------------------------------- akış
def storage():
    return optuna.storages.RDBStorage(
        f"sqlite:///{DB_PATH.as_posix()}",
        heartbeat_interval=60, grace_period=180,
    )


def load_study(name):
    return optuna.load_study(study_name=f"{name}_{STUDY_VERSION[name]}", storage=storage())


def tune(name, X, y, n_trials, timeout=None):
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(seed=C.SEED, multivariate=True, group=True,
                                             n_startup_trials=10)
    study = optuna.create_study(
        study_name=f"{name}_{STUDY_VERSION[name]}", storage=storage(), load_if_exists=True,
        direction="maximize", sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    done = sum(t.state in (optuna.trial.TrialState.COMPLETE,
                           optuna.trial.TrialState.PRUNED) for t in study.trials)
    remaining = max(0, n_trials - done)
    log.info(f"{name}: {done} deneme önceden yapılmış, {remaining} deneme kaldı")
    if remaining:
        study.optimize(make_objective(name, X, y, pos_weight), n_trials=remaining,
                       timeout=timeout, callbacks=[log_trial(name, n_trials)],
                       gc_after_trial=True)
    return study


def export_study(name, study):
    df = study.trials_dataframe(attrs=("number", "value", "state", "datetime_start",
                                       "duration", "params", "user_attrs"))
    df["duration_seconds"] = df["duration"].dt.total_seconds()
    df = df.drop(columns=["duration"])
    df.to_csv(C.TABLE_DIR / f"tuning_{name}_trials.csv", index=False)
    try:
        imp = optuna.importance.get_param_importances(study, normalize=True)
        pd.Series(imp, name="importance").rename_axis("param").to_csv(
            C.TABLE_DIR / f"tuning_{name}_importance.csv")
    except Exception as e:  # koşullu parametreler veya az deneme
        log.warning(f"{name}: parametre önemi hesaplanamadı ({e})")


def finalize(name, study, X, y):
    """En iyi ayarla OOF tahmin, eşik seçimi ve tüm eğitim setinde son model."""
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    best = study.best_trial
    strategy, clf, sp = config_from_params(name, best.params, pos_weight)
    pipe = make_pipeline(name, strategy, clf, sp, y_train=y)

    oof, folds, cv_fit = cv_oof(pipe, X, y)
    thr, f1 = best_threshold(y, oof)
    np.save(C.MODEL_DIR / f"{name}_oof.npy", oof)
    folds.insert(0, "model", name)
    folds.to_csv(C.TABLE_DIR / f"tuning_{name}_best_folds.csv", index=False)

    t0 = time.perf_counter()
    final = clone(pipe).fit(X, y)
    final_fit = time.perf_counter() - t0
    joblib.dump(final, C.MODEL_DIR / f"{name}_final.joblib", compress=3)

    states = [t.state for t in study.trials]
    info = {
        "model": name,
        "strategy": strategy,
        "clf_params": clf,
        "sampler_params": sp,
        "best_trial": best.number,
        "cv_pr_auc": float(folds["pr_auc"].mean()),
        "cv_pr_auc_std": float(folds["pr_auc"].std()),
        "search_best_value": float(best.value),
        "threshold": thr,
        "oof_f1_at_threshold": f1,
        "n_complete": states.count(optuna.trial.TrialState.COMPLETE),
        "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "tuning_seconds": float(sum(t.duration.total_seconds() for t in study.trials
                                    if t.duration)),
        "cv_fit_seconds": cv_fit,
        "final_fit_seconds": final_fit,
        "xgb_device": {"XGB": xgb_device(), "RF": "cpu"}.get(name),
    }
    log.info(f"{name}: en iyi #{best.number} {strategy} | CV PR-AUC "
             f"{info['cv_pr_auc']:.4f} ± {info['cv_pr_auc_std']:.4f} | eşik {thr:.4f} "
             f"(OOF F1 {f1:.4f})")
    return info


def save_best(info):
    data = json.loads(BEST_JSON.read_text(encoding="utf-8")) if BEST_JSON.exists() else {}
    data[info["model"]] = info
    BEST_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def setup_logging():
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["LR", "RF", "XGB"], action="append",
                    help="ayarlanacak model (birden çok verilebilir); varsayılan: üçü")
    ap.add_argument("--trials", type=int, help="model başına toplam deneme sayısı")
    ap.add_argument("--timeout", type=float, help="model başına süre sınırı (sn)")
    ap.add_argument("--sample", type=float, help="hızlı deneme için eğitim setinin oranı")
    args = ap.parse_args(argv)

    setup_logging()
    X, _, y, _ = load_split()
    if args.sample:
        X = X.sample(frac=args.sample, random_state=C.SEED)
        y = y.loc[X.index]
    log.info(f"Eğitim: {len(y)} satır, {int(y.sum())} sahtekarlık | "
             f"XGBoost cihazı: {xgb_device()}")

    for name in args.model or ["XGB", "LR", "RF"]:
        n = args.trials or N_TRIALS[name]
        study = tune(name, X, y, n, args.timeout)
        export_study(name, study)
        save_best(finalize(name, study, X, y))
    log.info("Bitti.")


if __name__ == "__main__":
    main()
