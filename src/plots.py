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
        "axes.titleweight": "semibold",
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
                 fontweight="semibold", y=1.0)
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
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", y=0.985)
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
