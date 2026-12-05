"""Bildiri (IEEE, iki sütun) için sade şekiller.

Sunum grafiklerinden farkı: şekil içinde başlık yok (başlık altyazıda), genişlik tek
sütun (3,38 in), yazılar 7–8 pt. Çıktı: outputs/figures/paper/*.png (600 dpi) ve .pdf.
Çalıştırma: python -m src.paper_figs
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve

from . import config as C

OUT = C.FIG_DIR / "paper"
COL_W = 3.38  # inç; UBMK şablonunda sütun genişliği
MODELS = ["LR", "RF", "XGB"]
NAMES = {"LR": "Lojistik Regresyon", "RF": "Random Forest", "XGB": "XGBoost"}


def tr(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def tr_int(n):
    return f"{int(n):,}".replace(",", ".")


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": C.AXIS, "axes.linewidth": 0.6, "axes.labelcolor": C.INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": C.GRID, "grid.linewidth": 0.5,
        "xtick.color": C.INK_2, "ytick.color": C.INK_2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "text.color": C.INK, "legend.frameon": False, "savefig.dpi": 600,
        "figure.facecolor": "white", "pdf.fonttype": 42,
    })


def comma_axis(ax, which="both", d=1):
    f = mpl.ticker.FuncFormatter(lambda v, _: f"{round(v, 6):g}".replace(".", ","))
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    return OUT / f"{name}.png"


# ----------------------------------------------------------------- Şekil 1: deney akışı
def _box(ax, x, y, w, h, title, sub=None, strong=False, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                lw=1.1 if strong else 0.7, edgecolor=C.INK if strong else C.AXIS,
                                facecolor="#ececec" if strong else fill))
    ax.text(x + w / 2, y + h - 3.3, title, ha="center", va="center", fontsize=6.6, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + (h - 5.2) / 2, sub, ha="center", va="center", fontsize=5.8,
                color=C.INK_2, linespacing=1.15)


def _arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=C.INK_2, lw=0.8,
                                                    shrinkA=0, shrinkB=0, mutation_scale=7))


def _line(ax, xs, ys):
    ax.plot(xs, ys, color=C.INK_2, lw=0.8, solid_capstyle="butt")


def pipeline():
    fig, ax = plt.subplots(figsize=(COL_W, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 91)
    ax.axis("off")
    w, h = 30, 13
    _box(ax, 1, 77, w, h, "Ham veri", "284.807 işlem\n492 sahte")
    _box(ax, 35, 77, w, h, "Tekrar silme", "283.726 işlem\n473 sahte")
    _box(ax, 69, 77, w, h, "Bölme", "stratified %80 / %20\nseed = 42")
    _arrow(ax, (31, 83.5), (35, 83.5))
    _arrow(ax, (65, 83.5), (69, 83.5))
    _box(ax, 1, 58, w, h, "Eğitim seti", "226.980 işlem\n378 sahte")
    _box(ax, 69, 58, w, h, "Test seti", "56.746 işlem\n95 sahte (kilitli)")
    _arrow(ax, (84, 77), (84, 71))
    _line(ax, [84, 16], [74, 74])
    _arrow(ax, (16, 74), (16, 71))
    ax.add_patch(FancyBboxPatch((1, 17), 64, 37, boxstyle="round,pad=0,rounding_size=1.2", lw=0.7,
                                edgecolor=C.AXIS, facecolor="#f6f6f6", ls=(0, (3, 2))))
    ax.text(33, 50.5, "5 katlı stratified CV (yalnızca eğitim seti)", fontsize=5.8, color=C.INK_2,
            ha="center", va="center")
    bw, bh = 29, 13
    _box(ax, 3, 34, bw, bh, "Ölçekleme", "RobustScaler\n(Time, Amount)")
    _box(ax, 34, 34, bw, bh, "Dengeleme", "yok / sınıf ağırlığı\nSMOTE / RUS")
    _box(ax, 3, 19, bw, bh, "Model", "LR / RF\nXGBoost")
    _box(ax, 34, 19, bw, bh, "Optuna (TPE)", "hedef: PR-AUC\nmodel başına 100")
    _arrow(ax, (32, 40.5), (34, 40.5))
    _line(ax, [48.5, 48.5, 17.5], [34, 33, 33])
    _arrow(ax, (17.5, 33), (17.5, 32))
    _arrow(ax, (32, 25.5), (34, 25.5))
    _arrow(ax, (16, 58), (16, 54))
    _box(ax, 35, 1, 30, h, "Final model", "tüm eğitim seti\n+ OOF F1 eşiği")
    _box(ax, 69, 1, 30, h, "Test sonuçları", "PR-AUC, F1, MCC\nbootstrap %95 GA", strong=True)
    _arrow(ax, (50, 17), (50, 14))
    _arrow(ax, (65, 7.5), (69, 7.5))
    _arrow(ax, (84, 58), (84, 14))
    return save(fig, "p1_pipeline")


# ----------------------------------------------------------------- Şekil 2: dengeleme stratejileri
def strategy_heatmap():
    s = pd.read_csv(C.TABLE_DIR / "baseline_summary.csv")
    strat = ["none", "class_weight", "smote", "undersample"]
    cols = ["Yok", "Sınıf ağırlığı", "SMOTE", "RUS"]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.75), gridspec_kw={"hspace": 0.45})
    for ax, (metric, label) in zip(axes, [("pr_auc", "PR-AUC (eşikten bağımsız)"),
                                          ("f1", "F1 (varsayılan eşik 0,5)")]):
        M = np.array([[s[(s.model == m) & (s.strategy == st)][metric].iloc[0] for st in strat] for m in MODELS])
        SD = np.array([[s[(s.model == m) & (s.strategy == st)][metric + "_std"].iloc[0] for st in strat]
                       for m in MODELS])
        ax.imshow(M, cmap=mpl.colormaps["Blues"], vmin=0, vmax=1.05, aspect="auto")
        for i in range(3):
            for j in range(4):
                v = M[i, j]
                c = "white" if v > 0.6 else C.INK
                ax.text(j, i - 0.13, tr(v), ha="center", va="center", fontsize=6.6, color=c,
                        fontweight="bold" if v == M.max() else "normal")
                ax.text(j, i + 0.22, f"± {tr(SD[i, j])}", ha="center", va="center", fontsize=5.4, color=c)
        bi, bj = np.unravel_index(M.argmax(), M.shape)
        ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, lw=1.3, ec=C.INK))
        ax.set_xticks(range(4), cols)
        ax.set_yticks(range(3), ["LR", "RF", "XGBoost"])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(label, fontsize=7, loc="left", pad=3, fontweight="bold")
    return save(fig, "p2_strategy")


# ----------------------------------------------------------------- Şekil 3: PR eğrileri (test)
def pr_curves():
    pred = pd.read_csv(C.TABLE_DIR / "test_predictions.csv")
    best = json.load(open(C.TABLE_DIR / "tuning_best.json"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    widths = {"LR": 1.1, "RF": 2.2, "XGB": 1.0}
    for m in MODELS:
        p, r, t = precision_recall_curve(pred["y"], pred[m])
        ap = average_precision_score(pred["y"], pred[m])
        ax.step(r, p, where="post", color=C.MODEL_COLORS[m], lw=widths[m],
                label=f"{NAMES[m]} (PR-AUC {tr(ap)})")
        i = min(int(np.searchsorted(t, best[m]["threshold"])), len(t) - 1)
        ax.plot(r[i], p[i], "o", ms=4.5, color=C.MODEL_COLORS[m], mec="white", mew=0.8, zorder=5)
    prev = pred["y"].mean()
    ax.axhline(prev, color=C.AXIS, lw=0.7, ls="--")
    ax.text(0.01, prev + 0.025, f"rastgele sınıflandırıcı (%{tr(100 * prev, 2)})", fontsize=5.8, color=C.INK_2)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    comma_axis(ax)
    h, _ = ax.get_legend_handles_labels()
    h.append(mpl.lines.Line2D([], [], marker="o", ls="", color=C.INK_2, ms=4, label="seçilen eşik"))
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 0.07), handlelength=1.6)
    return save(fig, "p3_pr")


# ----------------------------------------------------------------- Şekil 4: eşik seçimi (OOF)
def threshold_curves():
    from .data import load_split
    _, _, y_tr, _ = load_split()
    best = json.load(open(C.TABLE_DIR / "tuning_best.json"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for m in MODELS:
        oof = np.load(C.MODEL_DIR / f"{m}_oof.npy")
        p, r, t = precision_recall_curve(y_tr.values, oof)
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        ax.plot(t, f1[:-1], color=C.MODEL_COLORS[m], lw=1.1, label=NAMES[m])
        thr = best[m]["threshold"]
        k = min(int(np.searchsorted(t, thr)), len(t) - 1)
        ax.plot(thr, f1[k], "o", ms=4, color=C.MODEL_COLORS[m], mec="white", mew=0.7, zorder=5)
        f05 = f1[min(int(np.searchsorted(t, 0.5)), len(t) - 1)]
        ax.plot(0.5, f05, "x", ms=4, color=C.MODEL_COLORS[m], mew=1.0, zorder=5)
    ax.axvline(0.5, color=C.AXIS, lw=0.7, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Karar eşiği")
    ax.set_ylabel("F1 (eğitim, kat dışı tahmin)")
    comma_axis(ax)
    h, _ = ax.get_legend_handles_labels()
    h += [mpl.lines.Line2D([], [], marker="o", ls="", color=C.INK_2, ms=4, label="seçilen eşik"),
          mpl.lines.Line2D([], [], marker="x", ls="", color=C.INK_2, ms=4, label="eşik 0,5")]
    ax.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
              handlelength=1.5)
    return save(fig, "p4_threshold")


# ----------------------------------------------------------------- Şekil 5: SHAP (XGBoost)
def shap_bar(top=10):
    s = pd.read_csv(C.TABLE_DIR / "shap_mean_abs_xgb.csv", index_col=0)["mean_abs_shap"]
    s = s.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.barh(range(len(s)), s.values, color=C.MODEL_COLORS["XGB"], height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, tr(v, 2), va="center", fontsize=6, color=C.INK)
    ax.set_yticks(range(len(s)), s.index)
    ax.set_xlabel("Ortalama |SHAP| (log-odds)")
    ax.set_xlim(0, s.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    comma_axis(ax, "x", 1)
    return save(fig, "p5_shap")


def main():
    style()
    for f in (pipeline, strategy_heatmap, pr_curves, threshold_curves, shap_bar):
        print(f())


if __name__ == "__main__":
    main()
