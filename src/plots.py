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


def _tr_tick(v, _pos=None):
    if abs(v) >= 1000:
        return tr_int(round(v))
    return f"{v:.10g}".replace(".", ",")


def turkish_ticks(fig):
    """Varsayılan (ScalarFormatter) eksen etiketlerinde ondalık ayırıcıyı virgül yapar."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is mpl.ticker.ScalarFormatter:
                axis.set_major_formatter(mpl.ticker.FuncFormatter(_tr_tick))


def save(fig, name):
    """PNG + PDF kaydeder, PNG yolunu döndürür."""
    turkish_ticks(fig)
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


def tr_thr(t):
    """Eşik: 0,995 üstünde daha fazla basamak (1'e yuvarlanmasın)."""
    if t >= 0.995:
        return tr_float(min(t, 0.999999), 6).rstrip("0")
    return tr_float(t, 3)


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
# Model renkleriyle (mavi/turuncu/yeşil) karışmasın diye ayrı tonlar
STRAT_COLORS = {"none": "#9c9c9c", "class_weight": "#7b61c9", "smote": "#c99a1a"}

PARAM_NAMES = {
    "strategy": "Dengeleme stratejisi", "C": "C (düzenlileştirme)", "penalty": "Ceza (L1/L2)",
    "n_estimators": "Ağaç sayısı", "max_depth": "En büyük derinlik",
    "min_samples_leaf": "Yaprakta en az örnek", "max_features": "Özellik oranı",
    "rf_class_weight": "Sınıf ağırlığı türü", "learning_rate": "Öğrenme oranı",
    "subsample": "Satır örnekleme", "colsample_bytree": "Sütun örnekleme",
    "min_child_weight": "En küçük çocuk ağırlığı", "scale_pos_weight": "scale_pos_weight",
    "smote_k": "SMOTE k", "smote_ratio": "SMOTE oranı",
    "colsample_bynode": "Düğüm başına sütun oranı",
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
        ax.step(best.index, best.values, where="post", color=C.INK, lw=1.8,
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
    kept = {m: importances[m][importances[m] >= 0.005].sort_values(ascending=False).head(top)
            for m in models}
    n_max = max(len(s) for s in kept.values())
    tops = {}
    for ax, m in zip(axes, models):
        s = kept[m]
        t = PARAM_NAMES.get(s.index[0], s.index[0])
        if not t.split()[0].isupper():  # cümle içinde küçük harf (C, SMOTE hariç)
            t = t[0].lower() + t[1:]
        tops[m] = t
        ys = np.arange(len(s))  # en önemli en üstte; çubuk kalınlığı panelden bağımsız
        ax.barh(ys, s.values, color=C.MODEL_COLORS[m], height=0.62)
        ax.set_yticks(ys)
        ax.set_yticklabels([PARAM_NAMES.get(p, p) for p in s.index])
        ax.set_ylim(n_max - 0.5, -0.5)
        for y, v in zip(ys, s.values):
            ax.text(v + 0.01, y, tr_pct(100 * v, 0), va="center", fontsize=8.5,
                    color=C.INK)
        ax.set_xlim(0, max(0.35, s.max() * 1.3))
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.grid(False)
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=C.INK)
        ax.set_title(C.MODEL_NAMES[m], fontsize=10.5, loc="left")
    short = {"LR": "LR'de", "RF": "RF'de", "XGB": "XGBoost'ta"}
    fig.suptitle("En etkili ayar " + ", ".join(f"{short.get(m, m)} {tops[m]}" for m in models),
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.08)
    fig.text(0.01, 0.98, "Optuna fANOVA önem skoru (model başına toplam %100); "
             "yalnızca tamamlanan denemeler, %0,5'in altındakiler gösterilmedi",
             fontsize=9, color=C.INK_2)
    return save(fig, "fig10_param_importance")


USED_DEVICE = {"LR": "cpu", "RF": "cpu", "XGB": "cuda"}


def plot_train_time(tt):
    """tt: outputs/tables/train_time.csv"""
    order = ["LR (CPU)", "RF (CPU)", "RF (CUDA)", "XGB (CPU)", "XGB (CUDA)"]
    g = tt.groupby("label")["seconds"].agg(["median", "min", "max"])
    g = g.reindex([o for o in order if o in g.index])
    names = {"LR (CPU)": "Lojistik Regresyon · CPU", "RF (CPU)": "Random Forest · CPU",
             "RF (CUDA)": "Random Forest · GPU",
             "XGB (CPU)": "XGBoost · CPU", "XGB (CUDA)": "XGBoost · GPU"}
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(g) + 0.8))
    ys = np.arange(len(g))[::-1]
    for y, (lab, row) in zip(ys, g.iterrows()):
        model = lab.split(" ")[0]
        gpu = "CUDA" in lab
        used = USED_DEVICE.get(model, "cpu") == ("cuda" if gpu else "cpu")
        ax.barh(y, row["median"], height=0.58, color=C.MODEL_COLORS[model],
                alpha=1 if used else 0.4)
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
    if "XGB (CUDA)" in g.index and "RF (CUDA)" in g.index:
        kx = g.loc["XGB (CPU)", "median"] / g.loc["XGB (CUDA)", "median"]
        kr = g.loc["RF (CPU)", "median"] / g.loc["RF (CUDA)", "median"]
        if kr >= 1:
            title = (f"GPU eğitimi XGBoost'ta {tr_float(kx, 1)}, Random Forest'ta "
                     f"{tr_float(kr, 1)} kat hızlandırıyor")
        else:
            title = (f"GPU, XGBoost'u {tr_float(kx, 1)} kat hızlandırıyor; derin ağaçlı "
                     f"Random Forest'ta CPU {tr_float(1 / kr, 1)} kat daha hızlı")
    elif "XGB (CUDA)" in g.index:
        k = g.loc["XGB (CPU)", "median"] / g.loc["XGB (CUDA)", "median"]
        title = f"GPU, XGBoost eğitimini CPU'ya göre {tr_float(k, 1)} kat hızlandırıyor"
    else:
        title = "En iyi ayarlarla eğitim süreleri"
    ax.set_title(title, pad=34)
    subtitle(ax, f"En iyi Optuna ayarları, 3 tekrarın medyanı (çizgi: en az–en çok); "
                 f"koyu: projede kullanılan cihaz\n"
                 f"CPU: {cpu} · GPU: {gpu_name}")
    return save(fig, "fig18_train_time")


# ======================================================= TEST DEĞERLENDİRMESİ
EVAL_MODELS = ["LR", "RF", "XGB"]
# Panel başlıkları için kısa adlar (RF uygulaması açıklaması lejant ve metinde)
SHORT_NAMES = {"LR": "Lojistik Regresyon", "RF": "Random Forest", "XGB": "XGBoost"}


def _legend_models(ax, extra=None, loc="lower left"):
    h = [mpl.lines.Line2D([], [], color=C.MODEL_COLORS[m], lw=2, label=C.MODEL_NAMES[m])
         for m in EVAL_MODELS]
    ax.legend(handles=h + (extra or []), loc=loc, fontsize=9)


def plot_roc(pred):
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.25})
    aucs = {}
    for m in EVAL_MODELS:
        fpr, tpr, _ = roc_curve(pred["y"], pred[m])
        aucs[m] = roc_auc_score(pred["y"], pred[m])
        for a in (ax, axz):
            a.plot(fpr, tpr, color=C.MODEL_COLORS[m], lw=2)
    ax.plot([0, 1], [0, 1], color=C.AXIS, lw=1, ls="--")
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı (recall)")
    ax.set_title("Tüm eğri", fontsize=10.5)
    axz.set_xlim(0, 0.01)
    axz.set_ylim(0.5, 1.0)
    axz.set_xlabel("Yanlış pozitif oranı (ilk %1)")
    axz.set_title("Yakınlaştırma: FPR ≤ %1", fontsize=10.5)
    axz.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: tr_pct(100 * v, 1)))
    h = [mpl.lines.Line2D([], [], color=C.MODEL_COLORS[m], lw=2,
                          label=f"{C.MODEL_NAMES[m]}  AUC {tr_float(aucs[m], 3)}")
         for m in EVAL_MODELS]
    ax.legend(handles=h, loc="lower right", fontsize=9)
    lo, hi = min(aucs.values()), max(aucs.values())
    fig.suptitle(f"ROC-AUC modelleri zor ayırıyor: hepsi {tr_float(lo, 3)}–{tr_float(hi, 3)} "
                 f"aralığında", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(0.01, 0.955, "Test seti; dengesiz veride ROC eğrisi düşük FPR bölgesinde "
             "ayrışıyor (sağ panel)", fontsize=9, color=C.INK_2)
    return save(fig, "fig11_roc")


def plot_pr(pred, best):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    fig, ax = plt.subplots(figsize=(7.2, 5))
    prev = pred["y"].mean()
    aps = {}
    widths = {"LR": 2, "RF": 3.6, "XGB": 1.7}  # RF altta kalın, XGB üstte ince
    for m in EVAL_MODELS:
        p, r, t = precision_recall_curve(pred["y"], pred[m])
        aps[m] = average_precision_score(pred["y"], pred[m])
        ax.step(r, p, where="post", color=C.MODEL_COLORS[m], lw=widths.get(m, 2),
                label=f"{C.MODEL_NAMES[m]}  PR-AUC {tr_float(aps[m], 3)}")
        thr = best[m]["threshold"]
        i = int(np.searchsorted(t, thr))
        i = min(i, len(t) - 1)
        ax.plot(r[i], p[i], "o", ms=8, color=C.MODEL_COLORS[m], mec="white", mew=1.5,
                zorder=5)
    ax.axhline(prev, color=C.AXIS, lw=1, ls="--")
    ax.text(0.01, prev + 0.015, f"rastgele sınıflandırıcı ({tr_pct(100 * prev, 2)})",
            fontsize=8.5, color=C.INK_2)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (yakalanan sahtekarlık oranı)")
    ax.set_ylabel("Precision (alarmların doğruluk oranı)")
    h, l = ax.get_legend_handles_labels()
    h.append(mpl.lines.Line2D([], [], marker="o", ls="", color=C.INK_2, ms=7,
                              label="seçilen eşik (OOF F1)"))
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.06), fontsize=9)
    rank = sorted(aps, key=aps.get, reverse=True)
    a, b = rank[0], rank[1]
    if aps[a] - aps[b] < 0.02:
        title = (f"Testte {SHORT_NAMES[a]} ve {SHORT_NAMES[b]} başa baş "
                 f"(PR-AUC {tr_float(aps[a], 3)} / {tr_float(aps[b], 3)})")
    else:
        title = f"Test setinde en yüksek PR-AUC {SHORT_NAMES[a]}: {tr_float(aps[a], 3)}"
    ax.set_title(title, pad=22)
    subtitle(ax, "Precision-recall eğrileri; noktalar eğitimde seçilen karar eşiği")
    return save(fig, "fig12_pr")


def plot_confusion(metrics):
    sub = metrics[metrics["threshold_kind"] == "OOF-F1"].set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"wspace": 0.12})
    for ax, m in zip(axes, EVAL_MODELS):
        r = sub.loc[m]
        M = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        shade = np.array([[0.08, 0.55], [0.55, 0.9]])
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "m", ["#ffffff", C.MODEL_COLORS[m]])
        ax.imshow(shade, cmap=cmap, vmin=0, vmax=1)
        names = [["Doğru negatif", "Yanlış alarm"], ["Kaçırılan", "Yakalanan"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i - 0.12, tr_int(M[i, j]), ha="center", va="center",
                        fontsize=15, fontweight="bold",
                        color="white" if shade[i, j] > 0.6 else C.INK)
                ax.text(j, i + 0.22, names[i][j], ha="center", va="center", fontsize=8.5,
                        color="white" if shade[i, j] > 0.6 else C.INK_2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Tahmin: normal", "Tahmin: sahte"], fontsize=8.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Gerçek:\nnormal", "Gerçek:\nsahte"] if m == EVAL_MODELS[0]
                           else [], fontsize=8.5)
        ax.tick_params(length=0)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{SHORT_NAMES[m]}  ·  eşik {tr_thr(r['threshold'])}",
                     fontsize=10, loc="left")
    tot = int(sub.iloc[0][["tp", "fn"]].sum())
    bm = sub["tp"].idxmax()
    fig.suptitle(f"{SHORT_NAMES[bm]}, testteki {tot} sahtekarlığın "
                 f"{int(sub.loc[bm, 'tp'])}'ini {int(sub.loc[bm, 'fp'])} yanlış alarmla yakalıyor",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.06)
    fig.text(0.01, 0.97, "Test seti karmaşıklık matrisleri; eşik eğitimdeki OOF tahminlerden "
             "F1'e göre seçildi", fontsize=9, color=C.INK_2)
    return save(fig, "fig13_confusion")


def plot_threshold(oof, y_train, best):
    from sklearn.metrics import precision_recall_curve
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, m in zip(axes, EVAL_MODELS):
        p, r, t = precision_recall_curve(y_train, oof[m])
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        col = C.MODEL_COLORS[m]
        ax.plot(t, p[:-1], color=col, lw=1.3, ls="--")
        ax.plot(t, r[:-1], color=col, lw=1.3, ls=":")
        ax.plot(t, f1[:-1], color=col, lw=2.2)
        thr = best[m]["threshold"]
        ax.axvline(thr, color=C.INK, lw=1)
        ax.axvline(0.5, color=C.AXIS, lw=1, ls="--")
        right = thr > 0.75
        ax.text(thr + (-0.02 if right else 0.02), 0.03, tr_thr(thr), fontsize=8.5,
                color=C.INK, ha="right" if right else "left",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Karar eşiği")
        ax.set_title(f"{SHORT_NAMES[m]}  ·  F1 {tr_float(best[m]['oof_f1_at_threshold'], 3)}",
                     fontsize=10, loc="left")
    axes[0].set_ylabel("Skor (eğitim, OOF)")
    h = [mpl.lines.Line2D([], [], color=C.INK, lw=2.2, label="F1"),
         mpl.lines.Line2D([], [], color=C.INK, lw=1.3, ls="--", label="Precision"),
         mpl.lines.Line2D([], [], color=C.INK, lw=1.3, ls=":", label="Recall"),
         mpl.lines.Line2D([], [], color=C.AXIS, lw=1, ls="--", label="varsayılan 0,5")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=9)
    fig.suptitle("Karar eşiği eğitimdeki kat dışı tahminlerden F1'e göre seçildi",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.07)
    fig.text(0.01, 0.975, "Dikey siyah çizgi seçilen eşik; test seti eşik seçiminde "
             "kullanılmadı", fontsize=9, color=C.INK_2)
    return save(fig, "fig14_threshold")


def plot_feature_importance(models, feature_names, top=15):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.35})
    tops = {}
    for ax, m in zip(axes, ["RF", "XGB"]):
        clf = models[m].named_steps["clf"]
        imp = pd.Series(clf.feature_importances_, index=feature_names)
        imp = imp / imp.sum()
        s = imp.sort_values().tail(top)
        tops[m] = s.index[-1]
        ax.barh(s.index, s.values, color=C.MODEL_COLORS[m], height=0.65)
        for y, v in enumerate(s.values):
            ax.text(v + 0.003, y, tr_pct(100 * v, 1), va="center", fontsize=8, color=C.INK)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.grid(False)
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=C.INK)
        ax.set_xlim(0, s.max() * 1.25)
        kind = "kazanç (gain)"
        ax.set_title(f"{C.MODEL_NAMES[m]}  ·  {kind}", fontsize=10, loc="left")
    same = tops["RF"] == tops["XGB"]
    title = (f"İki model de en çok {tops['RF']}'e dayanıyor" if same else
             f"En önemli özellik RF'de {tops['RF']}, XGBoost'ta {tops['XGB']}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(0.01, 0.955, f"Modelin kendi özellik önemi, toplam %100'e ölçeklendi; ilk {top}",
             fontsize=9, color=C.INK_2)
    return save(fig, "fig15_feature_importance")


def plot_shap(shap_values, X, top=12, max_points=4000, seed=C.SEED):
    """shap_values: (n, p) dizi (bias sütunu hariç), X: aynı satırlar, aynı sütunlar."""
    rng = np.random.default_rng(seed)
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top]
    idx = rng.choice(len(X), size=min(max_points, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "shap", ["#1b64be", "#cfcfcf", "#c62f30"])
    for row, j in enumerate(order[::-1]):
        sv = shap_values[idx, j]
        fv = X.iloc[idx, j].values
        lo, hi = np.nanpercentile(fv, [5, 95])
        c = np.clip((fv - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = rng.normal(0, 0.11, len(sv))
        ax.scatter(sv, row + jitter, c=c, cmap=cmap, s=5, alpha=0.6, linewidths=0)
    ax.axvline(0, color=C.AXIS, lw=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([X.columns[j] for j in order[::-1]], fontsize=9.5, color=C.INK)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP değeri (log-odds; sağa doğru sahtekarlık olasılığı artar)")
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["düşük", "yüksek"], fontsize=8.5)
    cb.set_label("Özellik değeri", fontsize=9, color=C.INK_2)
    cb.outline.set_visible(False)
    f0 = X.columns[order[0]]
    ax.set_title(f"XGBoost kararlarını en çok {f0} belirliyor", pad=22)
    subtitle(ax, f"Test setinden rastgele {tr_int(len(idx))} işlem; ilk {top} özellik, "
                 "ortalama |SHAP| sırasıyla")
    return save(fig, "fig16_shap")


def plot_calibration(pred, min_n=20):
    """Güvenilirlik diyagramı. Sahtekarlık oranı çok düşük olduğu için kutular
    logaritmik aralıklı; en az min_n işlem içeren kutular çizilir."""
    from sklearn.metrics import brier_score_loss
    edges = np.array([0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 0.9, 1.0 + 1e-9])
    # Testte sıfır olmayan en küçük oran 1/56.746 ≈ 1,8e-5; alt sınır bunun altında.
    floor = 1e-5
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([floor, 1], [floor, 1], color=C.AXIS, lw=1, ls="--")
    briers, eces, logerr = {}, {}, {}
    y = pred["y"].values
    for m in EVAL_MODELS:
        p = pred[m].values
        briers[m] = brier_score_loss(y, p)
        b = np.digitize(p, edges) - 1
        xs, ys, errs, ece = [], [], [], 0.0
        for k in range(len(edges) - 1):
            mask = b == k
            if mask.sum() >= min_n:
                xs.append(max(p[mask].mean(), floor))
                ys.append(y[mask].mean())
                errs.append(abs(np.log10(max(ys[-1], floor)) - np.log10(xs[-1])))
                ece += mask.mean() * abs(ys[-1] - p[mask].mean())
        eces[m], logerr[m] = ece, float(np.mean(errs))
        xs, ys = np.array(xs), np.array(ys)
        zero = ys == 0
        ys_plot = np.where(zero, floor * 1.2, ys)
        col = C.MODEL_COLORS[m]
        ax.plot(xs, ys_plot, lw=2, color=col,
                label=f"{SHORT_NAMES[m]}  Brier {tr_float(briers[m], 4)} · "
                      f"ECE {tr_float(eces[m], 4)}")
        ax.plot(xs[~zero], ys_plot[~zero], "o", ms=6, color=col, mec="white", mew=1)
        ax.plot(xs[zero], ys_plot[zero], "o", ms=6, mfc="white", mec=col, mew=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(floor, 1.05)
    ax.set_ylim(floor, 1.05)
    fmt = mpl.ticker.FuncFormatter(
        lambda v, _: tr_pct(100 * v, 3 if v < 1e-4 else 2 if v < 0.01 else 0))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Ortalama tahmin olasılığı (log ölçek)")
    ax.set_ylabel("Gerçek sahtekarlık oranı (log ölçek)")
    ax.legend(loc="upper left", fontsize=9)
    bm = min(logerr, key=logerr.get)
    ax.set_title(f"Olasılıkları köşegene en yakın model {SHORT_NAMES[bm]}", pad=34)
    subtitle(ax, f"Test seti; logaritmik aralıklı kutular (en az {min_n} işlem)\n"
                 "Kesikli çizgi mükemmel kalibrasyon; içi boş nokta: kutuda sahtekarlık yok")
    return save(fig, "fig17_calibration")


# ========================================================== LİTERATÜR
LIT_ROWS = [  # (etiket, çalışma, yıl, model eşlemesi)
    ("Bu çalışma (test seti)", None, None, {"LR": "LR", "RF": "RF", "XGB": "XGB"}),
    ("Leevy vd., 2023", "Leevy vd.", 2023, {"LR": "LR", "RF": "RF", "XGB": "XGB"}),
    ("Salekshahrezaee vd., 2023", "Salekshahrezaee vd.", 2023, {"RF": "RF", "XGB": "XGB"}),
    ("Hashemi vd., 2023", "Hashemi vd.", 2023, {"LR": "LR", "XGB": "XGB"}),
    ("Alarfaj vd., 2022", "Alarfaj vd.", 2022, {"LR": "LR", "RF": "RF", "XGB": "XGB"}),
    ("Ileberi vd., 2022", "Ileberi vd.", 2022, {"LR": "LR", "RF": "RF"}),
    ("Ileberi vd., 2021", "Ileberi vd.", 2021, {"LR": "LR", "RF": "RF", "XGB": "XGB"}),
    ("Ileberi vd., 2021\nSMOTE bölmeden önce", "Ileberi vd.", 2021,
     {"LR": "LR_SMOTE_ADA", "RF": "RF_SMOTE_ADA", "XGB": "XGB_SMOTE_ADA"}),
]


def plot_literature(lit, ours):
    """lit: literature/literature.csv, ours: {model: test F1 (OOF eşiği)}."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    ys = np.arange(len(LIT_ROWS))[::-1]
    for ax, m in zip(axes, EVAL_MODELS):
        col = C.MODEL_COLORS[m]
        for y, (label, study, year, mapping) in zip(ys, LIT_ROWS):
            if m not in mapping:
                ax.text(0.02, y, "yok", va="center", fontsize=8, color=C.AXIS)
                continue
            if study is None:
                v, proto = ours[m], "ours"
            else:
                r = lit[(lit.study == study) & (lit.year == year) & (lit.model == mapping[m])]
                if r.empty:
                    continue
                v, proto = float(r.f1.iloc[0]), r.protocol.iloc[0]
            ax.plot([0, v], [y, y], color=C.GRID, lw=1, zorder=1)
            kw = dict(ms=8, color=col, zorder=3)
            if proto == "ours":
                ax.plot(v, y, "o", ms=11, color=col, mec=C.INK, mew=1.4, zorder=4)
            elif proto == "leak":
                ax.plot(v, y, "o", mfc="white", mec=col, mew=1.8, **{k: kw[k] for k in ("ms", "zorder")})
            elif proto == "unclear":
                ax.plot(v, y, "D", ms=6.5, color=col, zorder=3)
            else:
                ax.plot(v, y, "o", **kw)
            right = v > 0.9
            ax.text(v + (-0.03 if right else 0.03), y + 0.28, tr_float(v, 3), fontsize=8,
                    ha="right" if right else "left", va="center",
                    color=C.INK, fontweight="bold" if proto == "ours" else "normal")
        ax.set_xlim(0, 1.04)
        ax.set_ylim(-0.6, len(LIT_ROWS) - 0.4)
        ax.set_xlabel("F1 (sahtekarlık sınıfı)")
        ax.set_title(SHORT_NAMES[m], fontsize=10.5, loc="left", color=col)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: tr_float(v, 1)))
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in LIT_ROWS], fontsize=9, color=C.INK)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0)
    # Hashemi LR: 0,5 eşiğinde sınıf ağırlıklı LR
    h = [mpl.lines.Line2D([], [], marker="o", ls="", color=C.INK_2, ms=7,
                          label="gerçek sınıf dağılımında test/CV"),
         mpl.lines.Line2D([], [], marker="D", ls="", color=C.INK_2, ms=6,
                          label="değerlendirme protokolü belirsiz"),
         mpl.lines.Line2D([], [], marker="o", ls="", mfc="white", mec=C.INK_2, mew=1.6, ms=7,
                          label="SMOTE bölmeden önce (test setinde sentetik örnek)")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.55, -0.01), fontsize=8.5)
    trees = lit[lit.model.isin(["RF", "XGB"])]
    real = trees[trees.protocol == "real"].f1
    leak = lit[(lit.protocol == "leak") & lit.model.str.match(r"^(RF|XGB)_")].f1
    lo, hi = tr_float(leak.min(), 2), tr_float(leak.max(), 2)
    leak_txt = f"≈{hi}" if lo == hi else f"{lo}–{hi}"
    fig.suptitle(f"Ağaç modellerinde F1 gerçek dağılımda {tr_float(real.min(), 2)}–"
                 f"{tr_float(real.max(), 2)}; SMOTE'u bölmeden önce uygulayan çalışmada "
                 f"{leak_txt}", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.06)
    fig.text(0.01, 0.975, "Aynı Kaggle veri seti (ULB); yayınlanan F1 değerleri, yalnızca precision ve "
             "recall verilmişse onlardan hesaplandı. Hashemi vd. LR: sınıf ağırlıklı, eşik 0,5",
             fontsize=8.5, color=C.INK_2)
    return save(fig, "fig19_literature")
