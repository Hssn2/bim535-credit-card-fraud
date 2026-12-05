"""notebooks/04_evaluation.ipynb dosyasını üretir."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md("# 04 · Test Seti Değerlendirmesi\n\n"
   "Optuna ile ayarlanan üç model (`outputs/models/<M>_final.joblib`) burada test setinde **bir kez** çalıştırılır. "
   "Test seti ayar, eşik seçimi ve model seçiminde hiç kullanılmadı.\n\n"
   "Her model için iki eşik raporlanır: varsayılan 0,5 ve eğitimdeki kat dışı (OOF) tahminlerden F1'i en yüksek "
   "yapan eşik. Metriklerin %95 güven aralıkları 1.000 bootstrap örneklemiyle hesaplanır."),
code("import json, sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n\n"
     "import numpy as np\nimport pandas as pd\nimport xgboost as xgb\nfrom IPython.display import Image, display\n\n"
     "from src import config as C\nfrom src import final_eval as FE\nfrom src import plots as P\nfrom src.data import load_split\n\n"
     "P.set_style()\npd.set_option('display.float_format', lambda v: f'{v:.4f}')\n"
     "MODELS = ['LR', 'RF', 'XGB']\n"
     "best = json.loads((C.TABLE_DIR / 'tuning_best.json').read_text(encoding='utf-8'))\n"
     "X_train, X_test, y_train, y_test = load_split()\n"
     "print(f'Test: {len(y_test)} işlem, {int(y_test.sum())} sahtekarlık')"),
md("## Test seti tahminleri ve metrikler"),
code("if FE.METRIC_CSV.exists() and FE.PRED_CSV.exists():\n"
     "    pred = pd.read_csv(FE.PRED_CSV, index_col=0)\n    metrics = pd.read_csv(FE.METRIC_CSV)\n"
     "else:\n    pred = FE.predict_test()\n    metrics = FE.evaluate(pred, best)\n"
     "print('Kaydedilen dosyalar:', FE.PRED_CSV.name, FE.METRIC_CSV.name)"),
code("def ci(r, m, d=3):\n"
     "    f = lambda v: f'{v:.{d}f}'.replace('.', ',')\n"
     "    return f\"{f(r[m])} [{f(r[m + '_low'])}–{f(r[m + '_high'])}]\"\n\n"
     "def table(kind):\n    rows = []\n"
     "    for _, r in metrics[metrics.threshold_kind == kind].iterrows():\n"
     "        rows.append({'Model': C.MODEL_NAMES[r.model], 'Eşik': f'{r.threshold:.3f}'.replace('.', ','),\n"
     "                     'PR-AUC': ci(r, 'pr_auc'), 'ROC-AUC': ci(r, 'roc_auc'),\n"
     "                     'Precision': ci(r, 'precision'), 'Recall': ci(r, 'recall'),\n"
     "                     'F1': ci(r, 'f1'), 'MCC': ci(r, 'mcc'),\n"
     "                     'TP': r.tp, 'FP': r.fp, 'FN': r.fn})\n"
     "    return pd.DataFrame(rows).set_index('Model')\n\n"
     "t_oof = table('OOF-F1')\nt_oof.to_csv(C.TABLE_DIR / 'test_summary_oof_threshold.csv')\nt_oof"),
md("Varsayılan 0,5 eşiğinde:"),
code("t05 = table('0,5')\nt05.to_csv(C.TABLE_DIR / 'test_summary_05_threshold.csv')\nt05"),
md("## Çapraz doğrulama ile test karşılaştırması\n\n"
   "CV PR-AUC eğitim setinde, test PR-AUC ayrılmış %20'de. Test değeri CV aralığında kalıyorsa ayar aşırı uyum yapmamıştır."),
code("sub = metrics[metrics.threshold_kind == 'OOF-F1'].set_index('model')\n"
     "cmp = pd.DataFrame({m: {'CV PR-AUC': best[m]['cv_pr_auc'], 'CV std': best[m]['cv_pr_auc_std'],\n"
     "                        'Test PR-AUC': sub.loc[m, 'pr_auc'],\n"
     "                        'Test %95 GA alt': sub.loc[m, 'pr_auc_low'], 'Test %95 GA üst': sub.loc[m, 'pr_auc_high'],\n"
     "                        'OOF F1': best[m]['oof_f1_at_threshold'], 'Test F1': sub.loc[m, 'f1']}\n"
     "                    for m in MODELS}).T\ncmp.index = [C.MODEL_NAMES[m] for m in MODELS]\n"
     "cmp.to_csv(C.TABLE_DIR / 'cv_vs_test.csv')\ncmp"),
md("## Modeller arasındaki fark anlamlı mı?\n\n"
   "Aynı 1.000 bootstrap örnekleminde iki modelin PR-AUC farkı hesaplanır (eşleştirilmiş bootstrap). "
   "Aralık sıfırı içeriyorsa fark anlamlı değildir."),
code("from src.evaluate import paired_bootstrap_diff\n"
     "diff = paired_bootstrap_diff(pred['y'].values, {m: pred[m].values for m in MODELS},\n"
     "                             [('RF', 'LR'), ('XGB', 'LR'), ('RF', 'XGB')])\n"
     "diff.to_csv(C.TABLE_DIR / 'paired_diff_pr_auc.csv', index=False)\n"
     "diff.assign(cift=diff.a.map(C.MODEL_NAMES) + ' − ' + diff.b.map(C.MODEL_NAMES)).set_index('cift')[['diff_mean', 'low', 'high', 'p_le_0']]"),
md("Hangi sahtekarlıklar kaçırılıyor? Her modelin kendi eşiğinde yakaladığı sahtekarlıklar:"),
code("fraud = pred['y'].values == 1\n"
     "caught = {m: (pred[m].values >= best[m]['threshold']) & fraud for m in MODELS}\n"
     "print('Testteki sahtekarlık:', int(fraud.sum()))\n"
     "print('Üç modelin de yakaladığı:', int((caught['LR'] & caught['RF'] & caught['XGB']).sum()))\n"
     "print('En az bir modelin yakaladığı:', int((caught['LR'] | caught['RF'] | caught['XGB']).sum()))\n"
     "print('Üç modelin de kaçırdığı:', int((fraud & ~caught['LR'] & ~caught['RF'] & ~caught['XGB']).sum()))"),
md("## Eğriler"),
code("display(Image(P.plot_pr(pred, best), width=650))"),
code("display(Image(P.plot_roc(pred), width=900))"),
md("## Karmaşıklık matrisleri (OOF-F1 eşiği)"),
code("display(Image(P.plot_confusion(metrics), width=900))"),
md("## Eşik seçimi (eğitim, OOF)"),
code("oof = {m: np.load(C.MODEL_DIR / f'{m}_oof.npy') for m in MODELS}\n"
     "display(Image(P.plot_threshold(oof, y_train.values, best), width=900))"),
md("## Kalibrasyon"),
code("display(Image(P.plot_calibration(pred), width=600))"),
md("## Özellik önemi ve SHAP"),
code("models = {m: FE.load_model(m) for m in ['RF', 'XGB']}\n"
     "feat = list(models['XGB'].named_steps['prep'].get_feature_names_out())\n"
     "display(Image(P.plot_feature_importance(models, feat), width=900))"),
code("prep, clf = models['XGB'].named_steps['prep'], models['XGB'].named_steps['clf']\n"
     "Xp = prep.transform(X_test)\n"
     "contrib = clf.get_booster().predict(xgb.DMatrix(Xp), pred_contribs=True)[:, :-1]\n"
     "X_shap = X_test[feat].reset_index(drop=True)\n"
     "shap_imp = pd.Series(np.abs(contrib).mean(axis=0), index=feat).sort_values(ascending=False)\n"
     "shap_imp.to_csv(C.TABLE_DIR / 'shap_mean_abs_xgb.csv', header=['mean_abs_shap'])\n"
     "display(shap_imp.head(10).to_frame('ortalama |SHAP|'))\n"
     "display(Image(P.plot_shap(contrib, X_shap), width=650))"),
md("## Yorum\n\n"
   "- **Ağaç modelleri başa baş, ikisi de LR'den iyi.** Test PR-AUC: Random Forest 0,825 [0,750–0,896], XGBoost 0,819 [0,741–0,892], "
   "Lojistik Regresyon 0,700 [0,601–0,797]. Eşleştirilmiş bootstrap'ta RF − XGBoost farkı +0,006 [−0,009; 0,022], yani anlamlı değil. "
   "RF − LR (+0,124 [0,061; 0,198]) ve XGBoost − LR (+0,118 [0,047; 0,194]) farkları anlamlı.\n"
   "- **Test değerleri CV'nin biraz altında** (ağaçlarda ~0,86 → ~0,82, LR'de 0,758 → 0,700) ama test güven aralıklarının içinde. "
   "Testte yalnızca 95 sahtekarlık var; tek bir işlem PR-AUC'yi birkaç binde bir oynatabiliyor.\n"
   "- **Seçilen eşikte en iyi denge XGBoost'ta:** 95 sahtekarlığın 73'ünü 1 yanlış alarmla yakalıyor (precision 0,986, recall 0,768, F1 0,864). "
   "Random Forest 71 / 3 (F1 0,840), Lojistik Regresyon 72 / 15 (F1 0,791).\n"
   "- **Eşik seçimi en az model seçimi kadar önemli.** XGBoost 0,5 eşiğinde 18 yanlış alarm veriyor (F1 0,798); OOF'tan seçilen 0,894 eşiği "
   "yanlış alarmı 18'den 1'e indirirken yalnızca 2 sahtekarlık kaybettiriyor. Lojistik Regresyonda tersi: 0,5'te recall 0,579, seçilen 0,069 "
   "eşiğinde 0,758.\n"
   "- **20 sahtekarlığı üç model de kaçırıyor;** 70'ini üçü de yakalıyor. Modeller büyük ölçüde aynı işlemlerde başarılı ya da başarısız; "
   "basit bir topluluk (ensemble) büyük kazanç getirmeyebilir.\n"
   "- **Kalibrasyon:** SMOTE ile eğitilen ağaç modelleri orta olasılık aralığında sahtekarlığı abartıyor (RF ECE 0,0027). Dengeleme yapılmadan "
   "eğitilen LR köşegene en yakın. Olasılıklar risk skoru olarak kullanılacaksa ayrı bir kalibrasyon (izotonik veya Platt) gerekir.\n"
   "- **Özellikler:** İki ağaç modeli de en çok V14, V10, V12 ve V17'ye dayanıyor; bunlar keşifsel analizde (KS sıralaması) sınıfları en iyi "
   "ayıran özelliklerdi. SHAP grafiğinde düşük V14 ve V10 değerleri sahtekarlık olasılığını belirgin biçimde artırıyor."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/04_evaluation.ipynb")
print("ok")
