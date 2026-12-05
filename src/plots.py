"""Grafik stili, kaydetme yardımcıları ve EDA grafikleri.

Her grafik outputs/figures/ altına PNG (300 dpi) ve PDF olarak kaydedilir.
Başlıklar konuyu değil bulguyu söyler.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config as C
from .data import add_hour


# ---------------------------------------------------------------- stil
def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": C.INK_2,
        "axes.edgecolor": C.AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C.GRID,
        "grid.linewidth": 0.6,
        "xtick.color": C.INK_2,
        "ytick.color": C.INK_2,
        "text.color": C.INK,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
    })


def save(fig, name):
    """PNG + PDF kaydeder, PNG yolunu döndürür."""
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    return C.FIG_DIR / f"{name}.png"


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=C.INK_2, va="bottom")


# ------------------------------------------------- Türkçe sayı biçimi
def tr_int(n):
    return f"{int(n):,}".replace(",", ".")


def tr_float(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def tr_pct(x, d=2):
    return "%" + tr_float(x, d)


# ------------------------------------------------------------- fig01
def plot_class_distribution(df):
    counts = df[C.TARGET].value_counts().sort_index()
    total = counts.sum()
    rate = 100 * counts[1] / total

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    labels = [C.CLASS_NAMES[k] for k in counts.index]
    ax.barh(labels, counts.values, height=0.55,
            color=[C.CLASS_COLORS[k] for k in counts.index])
    ax.set_xscale("log")
    ax.set_xlim(1, counts.max() * 40)
    ax.invert_yaxis()
    for i, (k, v) in enumerate(counts.items()):
        ax.text(v * 1.25, i, f"{tr_int(v)}  ({tr_pct(100 * v / total, 2)})",
                va="center", fontsize=10, color=C.INK)
    ax.set_xlabel("İşlem sayısı (log ölçek)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=C.INK)
    ax.set_title(f"İşlemlerin yalnızca {tr_pct(rate, 2)}'si sahtekarlık", pad=22)
    subtitle(ax, f"{tr_int(total)} işlem, Eylül 2013, Avrupalı kart sahipleri")
    return save(fig, "fig01_class_distribution")


# ------------------------------------------------------------- fig02
def plot_amount_by_class(df):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    top = np.log10(df["Amount"].max() + 1)
    bins = np.linspace(0, top, 50)
    med = {}
    for k in (0, 1):
        a = df.loc[df[C.TARGET] == k, "Amount"]
        med[k] = a.median()
        la = np.log10(a + 1)
        if k == 0:
            ax.hist(la, bins=bins, density=True, histtype="stepfilled",
                    color=C.CLASS_COLORS[0], alpha=0.45, label=C.CLASS_NAMES[0])
        else:
            ax.hist(la, bins=bins, density=True, histtype="step", linewidth=2,
                    color=C.CLASS_COLORS[1], label=C.CLASS_NAMES[1])
        ax.axvline(np.log10(med[k] + 1), color=C.CLASS_COLORS[k], lw=1.2, ls="--")
    ticks = [0, 1, 10, 100, 1000, 10000]
    ax.set_xticks([np.log10(t + 1) for t in ticks])
    ax.set_xticklabels([tr_int(t) for t in ticks])
    ax.set_xlabel("İşlem tutarı (log ölçek)")
    ax.set_ylabel("Yoğunluk")
    ax.legend(loc="upper right")
    ax.set_title("Sahtekarlık işlemleri daha küçük tutarlarda yoğunlaşıyor", pad=22)
    subtitle(ax, f"Kesikli çizgiler medyan: sahtekarlık {tr_float(med[1])}, "
                 f"normal {tr_float(med[0])}")
    return save(fig, "fig02_amount_by_class")


# ------------------------------------------------------------- fig03
def plot_hourly(df):
    d = add_hour(df)
    g = d.groupby("Hour")[C.TARGET].agg(["count", "sum"])
    g["rate"] = 100 * g["sum"] / g["count"]
    overall = 100 * d[C.TARGET].mean()
    peak = g["rate"].idxmax()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5), sharex=True,
                                   gridspec_kw={"hspace": 0.25})
    ax1.bar(g.index, g["count"], width=0.75, color=C.CLASS_COLORS[0])
    ax1.set_ylabel("İşlem sayısı")
    ax1.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: tr_int(v)))
    ax1.grid(axis="x", visible=False)

    ax2.plot(g.index, g["rate"], color=C.CLASS_COLORS[1], lw=2, marker="o", ms=4)
    ax2.axhline(overall, color=C.INK_2, lw=1, ls="--")
    ax2.text(1.01, overall, f"ortalama\n{tr_pct(overall)}", ha="left", va="center",
             fontsize=8.5, color=C.INK_2, transform=ax2.get_yaxis_transform())
    ax2.annotate(f"{peak}. saat: {tr_pct(g.loc[peak, 'rate'])}",
                 (peak, g.loc[peak, "rate"]), xytext=(10, -4),
                 textcoords="offset points", fontsize=9, color=C.INK)
    ax2.set_ylabel("Sahtekarlık oranı (%)")
    ax2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: tr_float(v, 1)))
    ax2.set_xlabel("Saat (ilk işlemden itibaren, 24 saatlik döngü)")
    ax2.set_xticks(range(0, 24, 2))

    ratio = g.loc[peak, "rate"] / overall
    ax1.set_title(f"İşlemin azaldığı gece saatlerinde sahtekarlık oranı "
                  f"{tr_int(round(ratio))} katına çıkıyor", pad=22)
    subtitle(ax1, "Üstte saatlik işlem hacmi, altta saatlik sahtekarlık oranı (iki gün toplamı)")
    return save(fig, "fig03_hourly_fraud")


# ------------------------------------------------------------- fig04
def plot_correlation(df):
    feats = [c for c in df.columns if c != C.TARGET]
    corr = df[feats].corr()
    with_class = df[feats + [C.TARGET]].corr()[C.TARGET].drop(C.TARGET)
    with_class = with_class.reindex(with_class.abs().sort_values(ascending=True).index)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.6),
                                   gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "div", ["#1757ac", "#84b9f3", "#efefef", "#f5a3a3", "#c62f30"])
    im = ax1.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax1.set_xticks(range(len(feats)))
    ax1.set_xticklabels(feats, rotation=90, fontsize=7)
    ax1.set_yticks(range(len(feats)))
    ax1.set_yticklabels(feats, fontsize=7)
    ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8)
    ax1.set_title("Özellikler arası korelasyon", fontsize=11)

    colors = [C.CLASS_COLORS[1] if abs(v) >= 0.15 else C.CLASS_COLORS[0] for v in with_class]
    ax2.barh(with_class.index, with_class.values, color=colors, height=0.7)
    ax2.axvline(0, color=C.AXIS, lw=0.8)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_xlabel("Sınıf ile korelasyon")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Sınıf (sahtekarlık) ile korelasyon", fontsize=11)
    ax2.text(0.98, 0.02, "kırmızı: |r| ≥ 0,15", transform=ax2.transAxes, ha="right",
             va="bottom", fontsize=8.5, color=C.INK_2)

    top2 = with_class.abs().sort_values(ascending=False).index[:2].tolist()
    fig.suptitle(f"V bileşenleri birbirinden bağımsız; sınıfla en güçlü ilişki "
                 f"{top2[0]} ve {top2[1]}'te", x=0.06, ha="left", fontsize=12,
                 fontweight="bold", y=1.0)
    return save(fig, "fig04_correlation")


# ------------------------------------------------------------- fig05
def ks_ranking(df):
    feats = [c for c in df.columns if c != C.TARGET]
    n, f = df[df[C.TARGET] == 0], df[df[C.TARGET] == 1]
    ks = {c: ks_2samp(n[c], f[c]).statistic for c in feats}
    return pd.Series(ks).sort_values(ascending=False)


def plot_top_features(df, k=8):
    ks = ks_ranking(df)
    top = ks.index[:k].tolist()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharey=False)
    for ax, feat in zip(axes.flat, top):
        # Aralık her iki sınıfın da gövdesini kapsar; uç değerler kırpılmaz,
        # aralık dışında kalır (kırpma kenarlarda yapay yığılma yaratır).
        n_v = df.loc[df[C.TARGET] == 0, feat]
        f_v = df.loc[df[C.TARGET] == 1, feat]
        lo = min(n_v.quantile(0.001), f_v.quantile(0.01))
        hi = max(n_v.quantile(0.999), f_v.quantile(0.99))
        bins = np.linspace(lo, hi, 60)
        for cls in (0, 1):
            v = df.loc[df[C.TARGET] == cls, feat]
            if cls == 0:
                ax.hist(v, bins=bins, density=True, histtype="stepfilled",
                        color=C.CLASS_COLORS[0], alpha=0.45)
            else:
                ax.hist(v, bins=bins, density=True, histtype="step", lw=1.8,
                        color=C.CLASS_COLORS[1])
        ax.set_title(f"{feat}   KS = {tr_float(ks[feat])}", fontsize=10, loc="left")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.tick_params(labelsize=8)
    handles = [mpl.patches.Patch(color=C.CLASS_COLORS[0], alpha=0.45, label=C.CLASS_NAMES[0]),
               mpl.lines.Line2D([], [], color=C.CLASS_COLORS[1], lw=1.8, label=C.CLASS_NAMES[1])]
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle(f"{top[0]}, {top[1]} ve {top[2]} iki sınıfı en net ayıran özellikler",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.985)
    fig.text(0.01, 0.915, "Sınıflar arası Kolmogorov-Smirnov istatistiğine göre ilk 8 özellik; "
             "her panelde uç %1'lik kısım gösterilmedi", fontsize=9, color=C.INK_2)
    return save(fig, "fig05_top_features")


# ------------------------------------------------------------- fig06
def plot_tsne(df, n_normal=3000, seed=C.SEED):
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    fraud = df[df[C.TARGET] == 1]
    normal = df[df[C.TARGET] == 0].sample(n_normal, random_state=seed)
    sub = pd.concat([normal, fraud])
    X = StandardScaler().fit_transform(sub.drop(columns=[C.TARGET]))
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(X)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    y = sub[C.TARGET].values
    ax.scatter(emb[y == 0, 0], emb[y == 0, 1], s=9, c=C.CLASS_COLORS[0], alpha=0.5,
               linewidths=0, label=f"{C.CLASS_NAMES[0]} (rastgele {tr_int(n_normal)})")
    ax.scatter(emb[y == 1, 0], emb[y == 1, 1], s=12, c=C.CLASS_COLORS[1], alpha=0.85,
               edgecolors="white", linewidths=0.4,
               label=f"{C.CLASS_NAMES[1]} (tümü, {tr_int(len(fraud))})")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, markerscale=2)

    # Başlık için ayrışma ölçüsü: 10 en yakın komşusunun çoğu sahtekarlık olan
    # sahtekarlık noktalarının oranı.
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=11).fit(emb)
    idx = nn.kneighbors(emb[y == 1], return_distance=False)[:, 1:]
    purity = (y[idx].mean(axis=1) > 0.5).mean() * 100
    ax.set_title(f"t-SNE'de sahtekarlık işlemlerinin {tr_pct(purity, 0)}'i kendi "
                 f"kümesinde toplanıyor", pad=22)
    subtitle(ax, "10 en yakın komşusunun çoğu sahtekarlık olan noktaların oranı; "
                 "özellikler standartlaştırıldı")
    return save(fig, "fig06_tsne")


# ================================================================ YÖNTEM
def _box(ax, x, y, w, h, title, sub, strong=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.8 if strong else 1.1,
                                edgecolor=C.INK if strong else C.AXIS,
                                facecolor="#efefef" if strong else "white"))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=C.INK)
    ax.text(x + w / 2, y + (h - 3.6) / 2, sub, ha="center", va="center", fontsize=8,
            color=C.INK_2, linespacing=1.35)


def _arrow(ax, pts):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=C.INK_2, lw=1.1,
            solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=C.INK_2, lw=1.1,
                                shrinkA=0, shrinkB=0, mutation_scale=10))


def plot_pipeline(n_raw, n_raw_f, n_clean, n_clean_f, n_tr, n_tr_f, n_te, n_te_f):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 58)
    ax.axis("off")
    w, h = 19, 10
    col = [1, 22.5, 44, 65.5, 87]
    r1, r3 = 40, 2
    # 1. satır
    _box(ax, col[0], r1, w, h, "Ham veri", f"{tr_int(n_raw)} işlem\n{tr_int(n_raw_f)} sahtekarlık")
    _box(ax, col[1], r1, w, h, "Tekrarlar silindi",
         f"{tr_int(n_clean)} işlem\n{tr_int(n_clean_f)} sahtekarlık")
    _box(ax, col[2], r1, w, h, "Stratified bölme", "%80 eğitim · %20 test\nrandom_state = 42")
    _box(ax, col[3], r1, w, h, "Eğitim seti", f"{tr_int(n_tr)} işlem\n{tr_int(n_tr_f)} sahtekarlık")
    _box(ax, col[4], r1, w, h, "Test seti (kilitli)",
         f"{tr_int(n_te)} işlem\n{tr_int(n_te_f)} sahtekarlık")
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        _arrow(ax, [(col[a] + w, r1 + h / 2), (col[b], r1 + h / 2)])
    cx2, cx4 = col[2] + w / 2, col[4] + w / 2
    _arrow(ax, [(cx2, r1 + h), (cx2, 54.5), (cx4, 54.5), (cx4, r1 + h)])

    # 2. satır: CV kabı
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((0.2, 16.5), col[3] + w + 0.6, 19.5,
                                boxstyle="round,pad=0,rounding_size=1.5", linewidth=1,
                                edgecolor=C.AXIS, facecolor="#f9f9f9", linestyle=(0, (4, 3))))
    ax.text(1.5, 33.6, "Eğitim setinde 5 katlı stratified çapraz doğrulama  ·  "
            "örnekleme yalnızca eğitim katlarında", fontsize=8.5, color=C.INK_2, va="center")
    r2 = 19
    _box(ax, col[0], r2, w, h, "Ölçekleme", "RobustScaler\nTime, Amount")
    _box(ax, col[1], r2, w, h, "Dengeleme", "yok · sınıf ağırlığı\nSMOTE · alt örnekleme")
    _box(ax, col[2], r2, w, h, "Model", "Lojistik Regresyon\nRandom Forest · XGBoost")
    _box(ax, col[3], r2, w, h, "Optuna", "hedef: PR-AUC\n+ eşik seçimi (F1)")
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        _arrow(ax, [(col[a] + w, r2 + h / 2), (col[b], r2 + h / 2)])
    cx3 = col[3] + w / 2
    _arrow(ax, [(cx3, r1), (cx3, 36)])

    # 3. satır
    _box(ax, col[3], r3, w, h, "Final model", "tüm eğitim setinde\nyeniden eğitim")
    _box(ax, col[4], r3, w, h, "Son değerlendirme", "PR-AUC · F1 · MCC\nbootstrap %95 GA",
         strong=True)
    _arrow(ax, [(cx3, r2), (cx3, r3 + h)])
    _arrow(ax, [(col[3] + w, r3 + h / 2), (col[4], r3 + h / 2)])
    _arrow(ax, [(cx4, r1), (cx4, r3 + h)])

    ax.text(col[0], r3 + h / 2, "3 model × 4 dengeleme stratejisi = 12 yapılandırma\n"
            "her biri 5 katlı CV ile karşılaştırılır", fontsize=9, color=C.INK_2,
            va="center", linespacing=1.5)
    ax.set_title("Test seti yalnızca en son, bir kez kullanılıyor", pad=18)
    subtitle(ax, "Deney akışı: veri hazırlığı, çapraz doğrulama ile model seçimi, test değerlendirmesi")
    return save(fig, "fig07_pipeline")


# ======================================================= TABAN DENEYLER
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def plot_strategy_heatmap(summary):
    models = ["LR", "RF", "XGB"]
    strats = C.STRATEGIES
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"wspace": 0.08})
    panels = [("pr_auc", "PR-AUC (eşikten bağımsız)"), ("f1", "F1 (varsayılan eşik 0,5)")]
    for k, (ax, (metric, label)) in enumerate(zip(axes, panels)):
        M = summary.pivot(index="model", columns="strategy", values=metric).loc[models, strats]
        S = summary.pivot(index="model", columns="strategy",
                          values=f"{metric}_std").loc[models, strats]
        # Renk ölçeği panelin kendi aralığına göre: yakın değerlerin farkı görünür kalsın.
        lo = np.floor(M.values.min() * 20) / 20
        hi = np.ceil(M.values.max() * 20) / 20
        ax.imshow(M.values, cmap=SEQ_CMAP, vmin=lo, vmax=hi, aspect="auto")
        bi, bj = np.unravel_index(np.argmax(M.values), M.shape)
        ax.add_patch(mpl.patches.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False,
                                           edgecolor=C.INK, linewidth=2.2))
        for i in range(len(models)):
            for j in range(len(strats)):
                v = M.values[i, j]
                ax.text(j, i, f"{tr_float(v, 3)}\n± {tr_float(S.values[i, j], 3)}",
                        ha="center", va="center", fontsize=9.5, linespacing=1.3,
                        fontweight="bold" if (i, j) == (bi, bj) else "normal",
                        color="white" if (v - lo) / (hi - lo) > 0.5 else C.INK)
        ax.set_xticks(range(len(strats)))
        ax.set_xticklabels([C.STRATEGY_NAMES[s] for s in strats], fontsize=9)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([C.MODEL_NAMES[m] for m in models] if k == 0 else [], fontsize=9.5)
        ax.tick_params(length=0)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(label, fontsize=10.5, pad=8)
    best = summary.loc[summary["pr_auc"].idxmax()]
    pr = summary.pivot(index="model", columns="strategy", values="pr_auc")
    title = (f"En yüksek PR-AUC {C.MODEL_NAMES[best['model']]} + "
             f"{C.STRATEGY_NAMES[best['strategy']].lower()} ile ({tr_float(best['pr_auc'], 3)})")
    if (pr["undersample"] < pr["none"]).all():
        title += "; alt örnekleme her modelde PR-AUC'yi düşürüyor"
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.06)
    fig.text(0.01, 0.97, "Eğitim setinde 5 katlı stratified CV, ortalama ± standart sapma; "
             "varsayılan hiperparametreler. Renk ölçeği panel başına; çerçeve: panelin en iyisi",
             fontsize=9, color=C.INK_2)
    return save(fig, "fig08_strategy_heatmap")


# ================================================================ OPTUNA
STRAT_COLORS = {"none": "#8a8a8a", "class_weight": "#257de0", "smote": "#f47230"}

PARAM_NAMES = {
    "strategy": "Dengeleme stratejisi", "C": "C (düzenlileştirme)", "penalty": "Ceza (L1/L2)",
    "n_estimators": "Ağaç sayısı", "max_depth": "En büyük derinlik",
    "min_samples_leaf": "Yaprakta en az örnek", "max_features": "Özellik oranı",
    "rf_class_weight": "Sınıf ağırlığı türü", "learning_rate": "Öğrenme oranı",
    "subsample": "Satır örnekleme", "colsample_bytree": "Sütun örnekleme",
    "min_child_weight": "En küçük çocuk ağırlığı", "scale_pos_weight": "scale_pos_weight",
    "smote_k": "SMOTE k", "smote_ratio": "SMOTE oranı",
}


def _baseline_best(baseline, model):
    sub = baseline[(baseline["model"] == model) & (baseline["strategy"] != "undersample")]
    return float(sub["pr_auc"].max())


def plot_optuna_history(trials, baseline, models=("LR", "RF", "XGB")):
    """trials: {model: tuning_<model>_trials.csv DataFrame}"""
    fig, axes = plt.subplots(1, len(models), figsize=(11, 3.9), sharey=False,
                             gridspec_kw={"wspace": 0.22})
    gains = {}
    for ax, m in zip(axes, models):
        df = trials[m]
        done = df[df["state"] == "COMPLETE"].sort_values("number")
        n_pruned = int((df["state"] == "PRUNED").sum())
        for s, color in STRAT_COLORS.items():
            d = done[done["params_strategy"] == s]
            ax.scatter(d["number"], d["value"], s=16, color=color, alpha=0.75,
                       linewidths=0, label=C.STRATEGY_NAMES[s], zorder=2)
        best = done.set_index("number")["value"].cummax()
        ax.step(best.index, best.values, where="post", color=C.MODEL_COLORS[m], lw=2,
                zorder=3)
        base = _baseline_best(baseline, m)
        ax.axhline(base, color=C.INK_2, lw=1, ls="--", zorder=1)
        ax.text(0.99, base, "taban", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=8, color=C.INK_2)
        top = float(best.iloc[-1])
        gains[m] = (base, top)
        vals = done["value"]
        lo = min(base, vals.quantile(0.15)) - 0.02
        ax.set_ylim(lo, max(top, base) + 0.015)
        ax.set_title(f"{C.MODEL_NAMES[m]}", fontsize=10.5, loc="left", pad=20)
        ax.text(0, 1.02, f"en iyi {tr_float(top, 3)} · {len(done)} tamamlandı, "
                f"{n_pruned} budandı", transform=ax.transAxes, fontsize=8.5, color=C.INK_2,
                va="bottom")
        ax.set_xlabel("Deneme no")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: tr_float(v, 2)))
    axes[0].set_ylabel("CV PR-AUC")
    handles = [mpl.lines.Line2D([], [], marker="o", ls="", color=c, label=C.STRATEGY_NAMES[s])
               for s, c in STRAT_COLORS.items()]
    handles.append(mpl.lines.Line2D([], [], color=C.INK, lw=2, label="o ana kadar en iyi"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               fontsize=9)
    best_m = max(gains, key=lambda k: gains[k][1])
    b, t = gains[best_m]
    if t > b:
        title = (f"En yüksek PR-AUC {C.MODEL_NAMES[best_m]}'te: Optuna "
                 f"{tr_float(b, 3)} → {tr_float(t, 3)}")
    else:
        title = (f"Optuna taban sonucu geçemedi: en iyi {C.MODEL_NAMES[best_m]} "
                 f"{tr_float(t, 3)} (taban {tr_float(b, 3)})")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.12)
    fig.text(0.01, 1.03, "Eğitim setinde 5 katlı CV; kesikli çizgi aynı modelin taban "
             "deneylerdeki en iyisi (alt örnekleme hariç); budanan denemeler gösterilmedi",
             fontsize=9, color=C.INK_2)
    return save(fig, "fig09_optuna_history")


def plot_param_importance(importances, models=("LR", "RF", "XGB"), top=8):
    """importances: {model: Series(param -> önem)}"""
    fig, axes = plt.subplots(1, len(models), figsize=(11, 3.6),
                             gridspec_kw={"wspace": 0.75})
    for ax, m in zip(axes, models):
        s = importances[m]
        s = s[s >= 0.005].sort_values(ascending=True).tail(top)
        labels = [PARAM_NAMES.get(p, p) for p in s.index]
        ax.barh(labels, s.values, color=C.MODEL_COLORS[m], height=0.62)
        for y, v in enumerate(s.values):
            ax.text(v + 0.01, y, tr_pct(100 * v, 0), va="center", fontsize=8.5,
                    color=C.INK)
        ax.set_xlim(0, max(0.35, s.max() * 1.3))
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.grid(False)
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=C.INK)
        ax.set_title(C.MODEL_NAMES[m], fontsize=10.5, loc="left")
    fig.suptitle("PR-AUC'yi en çok etkileyen hiperparametreler", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", y=1.08)
    fig.text(0.01, 0.98, "Optuna fANOVA önem skoru (model başına toplam %100); "
             "yalnızca tamamlanan denemeler, %0,5'in altındakiler gösterilmedi",
             fontsize=9, color=C.INK_2)
    return save(fig, "fig10_param_importance")


def plot_train_time(tt):
    """tt: outputs/tables/train_time.csv"""
    order = ["LR (CPU)", "RF (CPU)", "XGB (CPU)", "XGB (CUDA)"]
    g = tt.groupby("label")["seconds"].agg(["median", "min", "max"])
    g = g.reindex([o for o in order if o in g.index])
    names = {"LR (CPU)": "Lojistik Regresyon · CPU", "RF (CPU)": "Random Forest · CPU",
             "XGB (CPU)": "XGBoost · CPU", "XGB (CUDA)": "XGBoost · GPU"}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ys = np.arange(len(g))[::-1]
    for y, (lab, row) in zip(ys, g.iterrows()):
        model = lab.split(" ")[0]
        gpu = "CUDA" in lab
        ax.barh(y, row["median"], height=0.58, color=C.MODEL_COLORS[model],
                alpha=1 if gpu or model != "XGB" else 0.45)
        ax.plot([row["min"], row["max"]], [y, y], color=C.INK, lw=1)
        ax.text(row["max"] * 1.12, y, f"{tr_float(row['median'], 1)} sn", va="center",
                fontsize=9.5, color=C.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([names[l] for l in g.index], fontsize=9.5, color=C.INK)
    ax.set_xscale("log")
    ax.set_xlim(g["min"].min() / 2, g["max"].max() * 6)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: tr_float(v, 1) if v < 1 else tr_int(v)))
    ax.set_xlabel("Tüm eğitim setinde eğitim süresi (sn, log ölçek)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    cpu = str(tt["cpu"].iloc[0])
    gpu_name = tt["gpu"].dropna().iloc[0] if tt["gpu"].notna().any() else "yok"
    if "XGB (CUDA)" in g.index:
        k = g.loc["XGB (CPU)", "median"] / g.loc["XGB (CUDA)", "median"]
        title = f"GPU, XGBoost eğitimini CPU'ya göre {tr_float(k, 1)} kat hızlandırıyor"
    else:
        title = "En iyi ayarlarla eğitim süreleri"
    ax.set_title(title, pad=34)
    subtitle(ax, f"En iyi Optuna ayarları, 3 tekrarın medyanı (çizgi: en az–en çok)\n"
                 f"CPU: {cpu} · GPU: {gpu_name}")
    return save(fig, "fig18_train_time")
