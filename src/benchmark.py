"""Eğitim süresi ölçümü: en iyi ayarlarla her model tüm eğitim setinde
3 kez eğitilir; RF (XGB-RF) ve XGBoost hem CPU'da hem (varsa) GPU'da ölçülür.

Çalıştırma:  python -m src.benchmark      (src.tuning bittikten sonra)
Çıktı:       outputs/tables/train_time.csv
"""
import json
import platform
import time

import pandas as pd
from sklearn.base import clone

from . import config as C
from .data import load_split
from .models import make_pipeline, xgb_device
from .tuning import BEST_JSON

REPEATS = 3


def cpu_name():
    try:
        import subprocess
        if platform.system() == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20).stdout.strip()
            return out or platform.processor()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def gpu_name():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def main():
    best = json.loads(BEST_JSON.read_text(encoding="utf-8"))
    X, _, y, _ = load_split()
    runs = [("LR", None), ("RF", "cpu"), ("XGB", "cpu")]
    if xgb_device() == "cuda":
        runs += [("RF", "cuda"), ("XGB", "cuda")]
    rows = []
    for name, device in runs:
        b = best[name]
        clf = dict(b["clf_params"])
        if device:
            clf["device"] = device
        pipe = make_pipeline(name, b["strategy"], clf, b["sampler_params"], y_train=y)
        for r in range(REPEATS):
            t0 = time.perf_counter()
            clone(pipe).fit(X, y)
            sec = time.perf_counter() - t0
            label = f"{name} ({device.upper() if device else 'CPU'})"
            rows.append({"model": name, "device": device or "cpu", "label": label,
                         "repeat": r, "seconds": sec})
            print(f"{label:<12} tekrar {r + 1}: {sec:.1f} sn", flush=True)
    df = pd.DataFrame(rows)
    df["cpu"] = cpu_name()
    df["gpu"] = gpu_name()
    df.to_csv(C.TABLE_DIR / "train_time.csv", index=False)
    print(df.groupby("label")["seconds"].median().round(2))


if __name__ == "__main__":
    main()
