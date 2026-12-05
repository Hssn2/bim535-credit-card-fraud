"""Model + dengesizlik stratejisi pipeline'ları.

Örnekleyiciler (SMOTE, alt örnekleme) imblearn.Pipeline içinde olduğu için
yalnızca eğitim verisine (CV'de yalnızca eğitim katlarına) uygulanır.
"""
from functools import lru_cache

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config as C
from .data import make_preprocessor


@lru_cache(maxsize=1)
def xgb_device() -> str:
    """CUDA destekli bir GPU varsa 'cuda', yoksa 'cpu'."""
    import json
    import warnings

    import xgboost as xgb
    if not xgb.build_info().get("USE_CUDA", False):
        return "cpu"
    try:
        # GPU yoksa XGBoost hata vermeden CPU'ya düşer; gerçekte kullanılan
        # cihazı eğitilen modelin ayarlarından okuyoruz.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1])
            b = xgb.train({"device": "cuda", "tree_method": "hist"}, d, num_boost_round=1)
        cfg = json.loads(b.save_config())
        return "cuda" if "cuda" in cfg["learner"]["generic_param"].get("device", "") else "cpu"
    except Exception:
        return "cpu"


def make_classifier(name, strategy, params=None, pos_weight=None):
    """params içinde verilen değerler varsayılanların önüne geçer
    (ör. Optuna'nın seçtiği class_weight, scale_pos_weight veya device)."""
    params = dict(params or {})
    balanced = "balanced" if strategy == "class_weight" else None
    if name == "LR":
        params.setdefault("max_iter", 3000)
        params.setdefault("class_weight", balanced)
        return LogisticRegression(random_state=C.SEED, **params)
    if name == "RF":
        params.setdefault("n_estimators", 100)
        params.setdefault("class_weight", balanced)
        params.setdefault("n_jobs", -1)
        return RandomForestClassifier(random_state=C.SEED, **params)
    if name == "XGB":
        if strategy == "class_weight":
            params.setdefault("scale_pos_weight", pos_weight)
        params.setdefault("device", xgb_device())
        params.setdefault("n_jobs", -1)
        return XGBClassifier(tree_method="hist", eval_metric="aucpr",
                             random_state=C.SEED, **params)
    raise ValueError(name)


def make_sampler(strategy, params=None):
    params = dict(params or {})
    if strategy == "smote":
        return SMOTE(random_state=C.SEED, **params)
    if strategy == "undersample":
        return RandomUnderSampler(random_state=C.SEED, **params)
    return None


def make_pipeline(name, strategy, clf_params=None, sampler_params=None, y_train=None):
    """name: LR | RF | XGB, strategy: none | class_weight | smote | undersample."""
    pos_weight = None
    if y_train is not None:
        pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    steps = [("prep", make_preprocessor())]
    sampler = make_sampler(strategy, sampler_params)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("clf", make_classifier(name, strategy, clf_params, pos_weight)))
    return Pipeline(steps)
