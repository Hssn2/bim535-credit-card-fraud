"""Proje genelinde kullanılan yollar ve sabitler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "creditcard.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
MODEL_DIR = ROOT / "outputs" / "models"

for _d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

KAGGLE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
DROP_DUPLICATES = True  # aynı satırın hem eğitim hem testte olmasını önler

TARGET = "Class"
SCALE_COLS = ["Time", "Amount"]  # V1-V28 zaten PCA çıktısı

# Renkler: modeller ve sınıflar tüm grafiklerde aynı renkle gösterilir.
MODEL_COLORS = {
    "LR": "#257de0",   # Lojistik Regresyon
    "RF": "#f47230",   # Random Forest
    "XGB": "#00b894",  # XGBoost
}
MODEL_NAMES = {
    "LR": "Lojistik Regresyon",
    "RF": "Random Forest (XGB-RF)",
    "XGB": "XGBoost",
}
CLASS_COLORS = {0: "#9c9c9c", 1: "#ec4647"}
CLASS_NAMES = {0: "Normal", 1: "Sahtekarlık"}

STRATEGIES = ["none", "class_weight", "smote", "undersample"]
STRATEGY_NAMES = {
    "none": "Yok",
    "class_weight": "Sınıf ağırlığı",
    "smote": "SMOTE",
    "undersample": "Alt örnekleme",
}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
