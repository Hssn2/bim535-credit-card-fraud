"""Veri yükleme, temizleme, bölme ve ön işleme."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from . import config as C


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Veri setini {C.KAGGLE_URL} adresinden indirip "
            f"data/ klasörüne koyun."
        )
    return pd.read_csv(path)


def add_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Time: ilk işlemden itibaren geçen saniye. Saat = (Time // 3600) mod 24."""
    out = df.copy()
    out["Hour"] = (out["Time"] // 3600 % 24).astype(int)
    return out


def summary(df: pd.DataFrame) -> dict:
    counts = df[C.TARGET].value_counts()
    dup_mask = df.duplicated()
    return {
        "satir": len(df),
        "sutun": df.shape[1],
        "normal": int(counts.get(0, 0)),
        "sahtekarlik": int(counts.get(1, 0)),
        "sahtekarlik_orani_yuzde": round(100 * counts.get(1, 0) / len(df), 4),
        "eksik_deger": int(df.isna().sum().sum()),
        "yinelenen_satir": int(dup_mask.sum()),
        "yinelenen_sahtekarlik": int(df.loc[dup_mask, C.TARGET].sum()),
    }


def clean(df: pd.DataFrame, drop_duplicates: bool = C.DROP_DUPLICATES) -> pd.DataFrame:
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split(df: pd.DataFrame, test_size=C.TEST_SIZE, seed=C.SEED):
    X = df.drop(columns=[C.TARGET])
    y = df[C.TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def make_preprocessor() -> ColumnTransformer:
    """Time ve Amount RobustScaler ile ölçeklenir, V1-V28 olduğu gibi geçer."""
    return ColumnTransformer(
        [("scale", RobustScaler(), C.SCALE_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def load_split():
    """Tüm deneylerin kullandığı tek giriş noktası: temiz veri + sabit bölme."""
    df = clean(load_raw())
    return split(df)
