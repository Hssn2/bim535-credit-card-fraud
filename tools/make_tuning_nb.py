"""notebooks/03_tuning.ipynb dosyasını üretir."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md("# 03 · Optuna ile Hiperparametre Ayarı\n\n"
   "Her modelde dengesizlik stratejisi (yok, sınıf ağırlığı, SMOTE) ve model hiperparametreleri birlikte aranır "
   "(TPE örnekleyici, MedianPruner). Amaç eğitim setinde 5 katlı CV ortalama PR-AUC. "
   "Her model için 100 deneme.\n\n"
   "Hesaplama `python -m src.tuning` ve `python -m src.benchmark` ile RTX 3080'li bilgisayarda yapıldı: "
   "XGBoost GPU'da, Lojistik Regresyon ve Random Forest CPU'da. Random Forest, XGBoost'un rastgele orman modu ile "
   "eğitildi (`src/models.py` → `XGBRandomForest`); derin ağaçlarda GPU CPU'dan yavaş kaldığı için CPU'da çalıştı. "
   "Bu notebook kaydedilen sonuçları okur."),
code("import json, sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\n"
     "import pandas as pd\nfrom IPython.display import Image, display\n\n"
     "from src import config as C\nfrom src import plots as P\n\n"
     "P.set_style()\npd.set_option('display.float_format', lambda v: f'{v:.4f}')\n"
     "MODELS = ['LR', 'RF', 'XGB']"),
md("## Ortam"),
code("print((C.TABLE_DIR / 'pc_env.txt').read_text(encoding='utf-8').split('\\n')[0:2])\n"
     "best = json.loads((C.TABLE_DIR / 'tuning_best.json').read_text(encoding='utf-8'))\n"
     "print('XGBoost cihazı:', best['XGB']['xgb_device'])"),
md("## En iyi ayarlar"),
code("rows = []\nfor m in MODELS:\n    b = best[m]\n"
     "    rows.append({'Model': C.MODEL_NAMES[m], 'Strateji': C.STRATEGY_NAMES[b['strategy']],\n"
     "                 'CV PR-AUC': b['cv_pr_auc'], '± std': b['cv_pr_auc_std'],\n"
     "                 'Eşik (OOF, F1)': b['threshold'], 'OOF F1': b['oof_f1_at_threshold'],\n"
     "                 'Tamamlanan': b['n_complete'], 'Budanan': b['n_pruned'],\n"
     "                 'Arama süresi (dk)': b['tuning_seconds'] / 60})\n"
     "summary = pd.DataFrame(rows).set_index('Model')\n"
     "summary.to_csv(C.TABLE_DIR / 'tuning_summary.csv')\nsummary"),
code("for m in MODELS:\n    print(C.MODEL_NAMES[m], best[m]['clf_params'], best[m]['sampler_params'])"),
md("## Taban deneylerle karşılaştırma"),
code("base = pd.read_csv(C.TABLE_DIR / 'baseline_summary.csv')\ncmp = []\n"
     "for m in MODELS:\n    sub = base[(base.model == m) & (base.strategy != 'undersample')]\n"
     "    b = sub.loc[sub.pr_auc.idxmax()]\n"
     "    cmp.append({'Model': C.MODEL_NAMES[m], 'Taban strateji': C.STRATEGY_NAMES[b.strategy],\n"
     "                'Taban PR-AUC': b.pr_auc, 'Optuna PR-AUC': best[m]['cv_pr_auc'],\n"
     "                'Fark': best[m]['cv_pr_auc'] - b.pr_auc})\n"
     "pd.DataFrame(cmp).set_index('Model')"),
md("## Optimizasyon geçmişi"),
code("trials = {m: pd.read_csv(C.TABLE_DIR / f'tuning_{m}_trials.csv') for m in MODELS}\n"
     "display(Image(P.plot_optuna_history(trials, base), width=900))"),
code("pd.concat({m: t['params_strategy'].where(t.state == 'COMPLETE').value_counts() for m, t in trials.items()}, axis=1)"),
md("## Hiperparametre önemi"),
code("imp = {m: pd.read_csv(C.TABLE_DIR / f'tuning_{m}_importance.csv', index_col=0)['importance'] for m in MODELS}\n"
     "display(Image(P.plot_param_importance(imp), width=900))"),
md("## Eğitim süresi: CPU ve GPU"),
code("tt = pd.read_csv(C.TABLE_DIR / 'train_time.csv')\n"
     "display(tt.groupby('label')['seconds'].median().to_frame('medyan sn'))\n"
     "display(Image(P.plot_train_time(tt), width=650))"),
md("## Yorum\n\n"
   "- **Optuna her modelde taban sonucu geçti, ama kazanç küçük:** LR 0,753 → 0,758, Random Forest 0,844 → 0,859, "
   "XGBoost 0,847 → 0,857. Farklar katlar arası standart sapmanın (~0,03) altında; varsayılan ayarlar bu veri setinde zaten güçlü.\n"
   "- **Ağaç modellerinde TPE hızla SMOTE'a yöneldi:** Random Forest'ta 100 denemenin 94'ü, XGBoost'ta 93'ü SMOTE'luydu. "
   "Lojistik Regresyonda en iyi seçenek dengeleme yapmamak (tamamlanan 65 denemenin 44'ü). Bu yüzden fANOVA'da \"dengeleme stratejisi\" "
   "önemi ~%1 görünüyor: tamamlanan denemelerin neredeyse hepsi aynı stratejiyi kullanıyor.\n"
   "- **En etkili ayarlar:** LR'de tek belirleyici C (%99). Random Forest'ta SMOTE oranı ve k birlikte %48; en iyi RF hafif bir aşırı örneklemeyle "
   "(azınlık/çoğunluk oranı 0,10, k = 9), 600 derin ağaç (derinlik 22) ve düğüm başına %21 sütunla geldi. XGBoost'ta en küçük çocuk ağırlığı (%31), "
   "derinlik ve satır örneklemesi öne çıkıyor; en iyi ayar 500 ağaç, öğrenme oranı 0,063, derinlik 10 ve daha güçlü bir SMOTE (oran 0,83).\n"
   "- **GPU her zaman hızlı değil:** XGBoost GPU'da 2,8 kat hızlandı (7,1 → 2,5 sn). Derin ağaçlı Random Forest ise GPU'da 3,2 kat yavaş "
   "(27,5 → 88,6 sn). Derin ağaçlarda düğüm sayısı katlanarak artıyor ve her düğüme çok az örnek düşüyor; GPU'nun paralelliği bu durumda iyi "
   "kullanılamıyor. Bu yüzden RF araması 6 çekirdekli CPU'da yapıldı (100 deneme, 118 dk)."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/03_tuning.ipynb")
print("ok")
