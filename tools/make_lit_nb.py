"""notebooks/05_literature.ipynb dosyasını üretir."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md("# 05 · Literatürle Karşılaştırma\n\n"
   "Aynı veri setini (Kaggle, ULB kredi kartı) kullanan altı indeksli dergi makalesi tam metinden okundu. "
   "Değerler makalelerin tablolarından alındı; yalnızca precision ve recall verilmişse F1 bunlardan hesaplandı. "
   "Kaynak listesi ve okuma notları: `literature/references.md`, `literature/notes.md`; sayılar: `literature/literature.csv`."),
code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\n"
     "import pandas as pd\nfrom IPython.display import Image, Markdown, display\n\n"
     "from src import config as C\nfrom src import plots as P\n\n"
     "P.set_style()\npd.set_option('display.max_colwidth', 80)\nROOT = Path.cwd().parent\n"
     "lit = pd.read_csv(ROOT / 'literature' / 'literature.csv')\n"
     "metrics = pd.read_csv(C.TABLE_DIR / 'test_metrics.csv')\n"
     "ours = metrics[metrics.threshold_kind == 'OOF-F1'].set_index('model')"),
md("## Çalışmalar"),
code("display(Markdown((ROOT / 'literature' / 'references.md').read_text(encoding='utf-8')))"),
md("## Raporlanan sonuçlar"),
code("cols = ['study', 'year', 'journal', 'model', 'balancing', 'precision', 'recall', 'f1', 'f1_source', "
     "'roc_auc', 'pr_auc', 'protocol', 'note']\nlit[cols]"),
md("## F1 karşılaştırması"),
code("display(Image(P.plot_literature(lit, ours['f1'].to_dict()), width=950))"),
md("## PR-AUC karşılaştırması\n\nPR-AUC'yi raporlayan tek çalışma Hashemi vd. (2023); stratified 5-katlı CV, yalnızca 6 özellik."),
code("best = pd.read_json(C.TABLE_DIR / 'tuning_best.json')\n"
     "rows = [{'Çalışma': 'Hashemi vd. 2023', 'Model': 'Derin öğrenme (en iyi)', 'Değerlendirme': '5-katlı CV', 'PR-AUC': 0.7922},\n"
     "        {'Çalışma': 'Hashemi vd. 2023', 'Model': 'CatBoost + LightGBM oylama', 'Değerlendirme': '5-katlı CV', 'PR-AUC': 0.7672},\n"
     "        {'Çalışma': 'Hashemi vd. 2023', 'Model': 'Lojistik Regresyon', 'Değerlendirme': '5-katlı CV', 'PR-AUC': 0.7361}]\n"
     "for m in ['RF', 'XGB', 'LR']:\n"
     "    rows.append({'Çalışma': 'Bu çalışma', 'Model': C.MODEL_NAMES[m], 'Değerlendirme': '5-katlı CV (eğitim)', 'PR-AUC': best[m]['cv_pr_auc']})\n"
     "    rows.append({'Çalışma': 'Bu çalışma', 'Model': C.MODEL_NAMES[m], 'Değerlendirme': 'test seti', 'PR-AUC': ours.loc[m, 'pr_auc']})\n"
     "pr = pd.DataFrame(rows)\npr.to_csv(C.TABLE_DIR / 'literature_pr_auc.csv', index=False)\npr.round(4)"),
md("## Yorum\n\n"
   "- **Ağaç modellerimiz gerçek dağılımda değerlendirilen çalışmaların üst bölümünde.** Test F1: XGBoost 0,864, Random Forest 0,840. "
   "Aynı koşuldaki (yeniden örneklenmemiş test veya CV) yayınlarda ağaç modelleri 0,70–0,87 arasında; en yükseği Ileberi vd. 2021'deki "
   "RF (0,874) ve Alfaiz ve Fati 2022'deki AllKNN-CatBoost (0,874).\n"
   "- **Lojistik Regresyonda en yüksek F1 bizde (0,791).** Diğer çalışmalar eşik seçimini anlatmıyor (scikit-learn varsayılanı 0,5); LR F1 değerleri 0,40–0,74. Hashemi vd.'nin sınıf "
   "ağırlıklı LR'si 0,5 eşiğinde F1 0,114 veriyor; bizim taban deneyimizdeki aynı yapılandırma da 0,113 vermişti. Fark modelden değil, eşik seçiminden geliyor.\n"
   "- **PR-AUC:** Raporlayan tek çalışmada en iyi değer 0,792 (CV). Bizim modellerin CV PR-AUC'si 0,857–0,859, test PR-AUC'si 0,819–0,825. "
   "Hashemi vd. yalnızca 6 özellik kullandığı için fark kısmen buradan gelebilir.\n"
   "- **Yöntemsel uyarı:** Ileberi vd. 2021 SMOTE'u eğitim/test bölmesinden önce uyguluyor; test setinde sentetik sahtekarlıklar olduğu için F1 "
   "≈1,00 çıkıyor. Khalid vd. 2024 de bölmeden önce alt örnekleme yaptığı için dengeli bir test setinde ölçüyor. Bu çalışmada dengeleme "
   "yalnızca eğitim katlarında (imblearn Pipeline) yapıldı; test seti gerçek dağılımda ve dokunulmadan bırakıldı.\n"
   "- **Sınırlılık:** Çalışmalar arası protokoller (CV ya da tek bölme, eşik, özellik seçimi) farklı; karşılaştırma yön göstericidir, "
   "kesin sıralama değildir. Alfaiz ve Fati'de precision ve recall sütunları yer değiştirmiş göründüğü için yalnızca F1 kullanıldı."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/05_literature.ipynb")
print("ok")
