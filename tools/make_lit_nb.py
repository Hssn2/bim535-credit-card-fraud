"""notebooks/05_literature.ipynb dosyasını üretir."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md("# 05 · Literatürle Karşılaştırma\n\n"
   "Aynı veri setini (Kaggle, ULB kredi kartı) kullanan yedi SCIE dergi makalesi tam metinden okundu "
   "(IEEE Access, Journal of Big Data, Expert Systems with Applications). "
   "Değerler makalelerin tablolarından alındı; yalnızca precision ve recall verilmişse F1 bunlardan hesaplandı. "
   "Kaynak listesi ve okuma notları: `literature/references.md`, `literature/notes.md`; sayılar: `literature/literature.csv`."),
code("import re\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\n"
     "import pandas as pd\nfrom IPython.display import Image, Markdown, display\n\n"
     "from src import config as C\nfrom src import plots as P\n\n"
     "P.set_style()\npd.set_option('display.max_colwidth', 80)\nROOT = Path.cwd().parent\n"
     "lit = pd.read_csv(ROOT / 'literature' / 'literature.csv')\n"
     "metrics = pd.read_csv(C.TABLE_DIR / 'test_metrics.csv')\n"
     "ours = metrics[metrics.threshold_kind == 'OOF-F1'].set_index('model')\n"
     "best = pd.read_json(C.TABLE_DIR / 'tuning_best.json')"),
md("## Çalışmalar"),
code("display(Markdown((ROOT / 'literature' / 'references.md').read_text(encoding='utf-8')))"),
md("## Raporlanan sonuçlar"),
code("cols = ['ref', 'study', 'year', 'journal', 'model', 'balancing', 'precision', 'recall', 'f1', 'f1_source', "
     "'roc_auc', 'pr_auc', 'protocol', 'note']\nlit[cols]"),
md("## F1 karşılaştırması"),
code("display(Image(P.plot_literature(lit, ours['f1'].to_dict()), width=950))"),
md("## Aynı protokolle karşılaştırma: Leevy vd. (2023)\n\n"
   "Leevy vd. de %80/%20 bölme kullanıyor, eğitim kısmında stratified 5-katlı CV yapıyor, F1'i en iyileyen eşiği eğitimden seçip "
   "%20'lik teste uyguluyor. Fark: onların RF ve XGBoost'u aşırı öğrenmeyi önlemek için sığ ağaçlarla (derinlik 4 ve 1) sınırlı; LR varsayılan ayarlarda."),
code("lv = lit[lit.study == 'Leevy vd.'].set_index('model')\n"
     "PLAIN = {'LR': 'Lojistik Regresyon', 'RF': 'Random Forest', 'XGB': 'XGBoost', 'CatBoost': 'CatBoost'}\n"
     "rows = []\n"
     "for m in ['LR', 'RF', 'XGB']:\n"
     "    rows.append({'Model': PLAIN[m], 'Kaynak': 'Leevy vd. 2023', 'Eşik': float(re.search(r'eşik[^0-9]*(\\d,\\d+)', lv.loc[m, 'note']).group(1).replace(',', '.')),\n"
     "                 'Precision': lv.loc[m, 'precision'], 'Recall': lv.loc[m, 'recall'], 'F1': lv.loc[m, 'f1'],\n"
     "                 'PR-AUC (CV)': lv.loc[m, 'pr_auc']})\n"
     "    rows.append({'Model': C.MODEL_NAMES[m], 'Kaynak': 'Bu çalışma', 'Eşik': round(ours.loc[m, 'threshold'], 4),\n"
     "                 'Precision': ours.loc[m, 'precision'], 'Recall': ours.loc[m, 'recall'], 'F1': ours.loc[m, 'f1'],\n"
     "                 'PR-AUC (CV)': best[m]['cv_pr_auc']})\n"
     "rows.append({'Model': 'CatBoost (derinlik 5)', 'Kaynak': 'Leevy vd. 2023', 'Eşik': 0.3541,\n"
     "             'Precision': lv.loc['CatBoost', 'precision'], 'Recall': lv.loc['CatBoost', 'recall'],\n"
     "             'F1': lv.loc['CatBoost', 'f1'], 'PR-AUC (CV)': lv.loc['CatBoost', 'pr_auc']})\n"
     "same = pd.DataFrame(rows)\nsame.to_csv(C.TABLE_DIR / 'literature_same_protocol.csv', index=False)\nsame.round(4)"),
md("## PR-AUC karşılaştırması\n\nPR-AUC'yi üç çalışma raporluyor: Hashemi vd. (2023; 5-katlı CV, 6 özellik), Leevy vd. (2023; eğitim kısmında 5-katlı CV ×10) ve Fanai ve Abbasimehr (2023; zaman sıralı test)."),
code("rows = [{'Çalışma': 'Hashemi vd. 2023', 'Model': 'Derin öğrenme (en iyi)', 'Değerlendirme': '5-katlı CV', 'PR-AUC': 0.7922},\n"
     "        {'Çalışma': 'Hashemi vd. 2023', 'Model': 'Lojistik Regresyon', 'Değerlendirme': '5-katlı CV', 'PR-AUC': 0.7361}]\n"
     "for m in ['CatBoost', 'XGB', 'RF', 'LR']:\n"
     "    rows.append({'Çalışma': 'Leevy vd. 2023', 'Model': PLAIN[m], 'Değerlendirme': '5-katlı CV ×10 (eğitim)',\n"
     "                 'PR-AUC': lv.loc[m, 'pr_auc']})\n"
     "fa = lit[lit.study == 'Fanai ve Abbasimehr'].set_index('model')\n"
     "for m, ad in [('AE_CNN_RNN', 'Otokodlayıcı + CNN-RNN'), ('CNN_RNN', 'CNN-RNN')]:\n"
     "    rows.append({'Çalışma': 'Fanai ve Abbasimehr 2023', 'Model': ad, 'Değerlendirme': 'zaman sıralı test', 'PR-AUC': fa.loc[m, 'pr_auc']})\n"
     "for m in ['RF', 'XGB', 'LR']:\n"
     "    rows.append({'Çalışma': 'Bu çalışma', 'Model': C.MODEL_NAMES[m], 'Değerlendirme': '5-katlı CV (eğitim)', 'PR-AUC': best[m]['cv_pr_auc']})\n"
     "    rows.append({'Çalışma': 'Bu çalışma', 'Model': C.MODEL_NAMES[m], 'Değerlendirme': 'test seti', 'PR-AUC': ours.loc[m, 'pr_auc']})\n"
     "pr = pd.DataFrame(rows)\npr.to_csv(C.TABLE_DIR / 'literature_pr_auc.csv', index=False)\npr.round(4)"),
md("## Yorum\n\n"
   "- **Aynı protokolü izleyen Leevy vd. (2023) ile karşılaştırınca ayarlanmış modellerimiz önde.** Test F1: XGBoost 0,864 (onlarda 0,829), "
   "Random Forest 0,840 (0,800), Lojistik Regresyon 0,791 (0,778). Çapraz doğrulama PR-AUC'si de aynı tabloyu veriyor: RF 0,859 (0,807), "
   "XGBoost 0,857 (0,826). LR'de değerler neredeyse aynı (0,758 ve 0,759); bu, veri hazırlama ve bölme düzeninin tutarlı olduğunu gösteriyor. "
   "Ağaç modellerindeki farkın başlıca nedeni model kapasitesi: Leevy vd. aşırı öğrenmeyi önlemek için sığ ağaçlar kullanıyor (RF 4, XGBoost 1). "
   "Onların en iyi modeli CatBoost (F1 0,869, PR-AUC 0,859) bizim XGBoost ile aynı düzeyde.\n"
   "- **Gerçek sınıf dağılımında değerlendirilen diğer çalışmalarda ağaç modelleri F1 0,70–0,87 arasında.** "
   "En yükseği Ileberi vd. 2021'deki RF (0,874). Fanai ve Abbasimehr (2023, ESWA) otokodlayıcı + CNN-RNN ile 0,837'ye ulaşıyor; "
   "PR-AUC'leri 0,751; zaman sıralı bölme kullandıkları için doğrudan kıyas yön göstericidir.\n"
   "- **Lojistik Regresyonda eşik seçimi belirleyici.** Hashemi vd.'nin sınıf ağırlıklı LR'si 0,5 eşiğinde F1 0,114 veriyor; "
   "bizim taban deneyimizdeki aynı yapılandırma da 0,113 vermişti. Eşik ayarlanınca LR 0,78–0,79'a çıkıyor (Leevy vd. ve bu çalışma).\n"
   "- **Yöntemsel uyarı:** Ileberi vd. 2021 SMOTE'u eğitim/test bölmesinden önce uyguluyor; test setinde sentetik sahtekarlıklar olduğu için F1 "
   "≈1,00 çıkıyor. Bu çalışmada dengeleme yalnızca eğitim katlarında (imblearn Pipeline) yapıldı; test seti gerçek dağılımda ve dokunulmadan bırakıldı.\n"
   "- **Sınırlılık:** Çalışmalar arası protokoller (CV ya da tek bölme, eşik, özellik seçimi) farklı; karşılaştırma yön göstericidir, "
   "kesin sıralama değildir. Doğrudan kıyas yalnızca Leevy vd. ile anlamlı."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/05_literature.ipynb")
print("ok")
