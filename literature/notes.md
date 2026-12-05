# Literatür notları (tam metinden)

## [1] Ileberi, Sun, Wang 2021 — IEEE Access 9:165286–165294, DOI 10.1109/ACCESS.2021.3134330 (SCIE, açık erişim)
- Veri: Kaggle ULB (284.807, %0,172). Yöntemler: DT, RF, ET, XGB, LR (+SVM anılıyor), SMOTE, AdaBoost; k-katlı CV; sklearn, Colab.
- Akış: SMOTE ÖNCE uygulanıyor, sonra eğitim/test bölmesi (Şekil 1, adım 1-2) → test setinde sentetik sahtekarlıklar var (sızıntı riski).
- Tablo 1 (SMOTE/AdaBoost yok): AC / RC / PR / MCC
  DT 99,91 / 75,57 / 79,83 / 0,78; RF 99,95 / 79,38 / 97,19 / 0,88; ET 99,95 / 78,19 / 96,29 / 0,86;
  XGB 99,90 / 59,39 / 84,04 / 0,71; LR 99,90 / 56,55 / 85,18 / 0,59
- Tablo 2 (SMOTE + AdaBoost): DT 99,67 / 99,00 / 98,79 / 0,98; RF 99,95 / 99,77 / 99,91 / 0,99;
  ET 99,98 / 99,96 / 99,93 / 0,99; XGB 99,98 / 99,97 / 99,92 / 0,99; LR 98,75 / 93,83 / 97,56 / 0,94
- Metinde DT recall 75,75 yazıyor, tabloda 75,57 (küçük tutarsızlık). PR-AUC/F1 raporlanmıyor.

## [2] Hashemi, Mirtaheri, Greco 2023 — IEEE Access 11:3034–3043, DOI 10.1109/ACCESS.2022.3232287 (SCIE, açık erişim)
- Veri: Kaggle ULB. Dengesizlik: örnekleme yok, sınıf ağırlığı (hiperparametre). Bayes optimizasyonu ile ayar.
  Bilgi kazancıyla en iyi 6 özellik seçilmiş; Time'dan saat özelliği türetilmiş. Değerlendirme: stratified 5-katlı CV ortalaması.
- Tablo 4 (Accuracy / ROC-AUC / Recall / Precision / F1 / MCC):
  LR 0,97477 / 0,9578 / 0,8730 / 0,0617 / 0,1143 / 0,2248
  LightGBM 0,99919 / 0,9472 / 0,7990 / 0,7534 / 0,7699 / 0,7727
  XGBoost 0,99923 / 0,9517 / 0,7949 / 0,7862 / 0,7830 / 0,7864
  CatBoost 0,99880 / 0,9390 / 0,8096 / 0,6431 / 0,7066 / 0,7158
  Oylama LGBM+XGB 0,99927 / 0,9522 / 0,8012 / 0,7901 / 0,7901 / 0,7925 (en iyi)
- Derin öğrenme (Tablo 5/metin): ROC-AUC 0,9401, F1 0,8132, MCC 0,8129, PR-AUC 0,7922.
- PR-AUC (Şekil 5): en yüksek CatBoost+LightGBM 0,7672, en düşük LR 0,7361.
- Not: LR sınıf ağırlığıyla 0,5 eşiğinde F1 0,11 — bizim taban deneydeki LR + sınıf ağırlığı (F1 0,113) ile aynı davranış.
- Not: Denklem 3–4'te recall/precision formülleri yanlış yazılmış (dizgi hatası).

## [3] Alfaiz & Fati 2022 — Electronics 11(4):662, DOI 10.3390/electronics11040662 (SCIE, MDPI açık erişim)
- Veri: Kaggle ULB. 9 algoritma (LR, KNN, DT, NB, RF, GBM, LightGBM, XGBoost, CatBoost) + en iyi 3'ü için 19 yeniden örnekleme.
  Stratified 5-katlı CV (80/20), ortalama. Hiperparametre ayarı anlatılmıyor (varsayılan).
- Tablo 2 (yeniden örneklemesiz) AUC / Acc / Recall / Precision / F1:
  LR 0,8483 / 0,9989 / 0,6971 / 0,6462 / 0,6688
  RF 0,9742 / 0,9996 / 0,9487 / 0,7846 / 0,8588
  XGBoost 0,9760 / 0,9996 / 0,9523 / 0,8008 / 0,8698
  CatBoost 0,9804 / 0,9996 / 0,9612 / 0,7967 / 0,8711
- SMOTE ile: XGBoost F1 0,8501 (AUC 0,9306); RF F1 0,8639 (AUC 0,9495). En iyi önerilen: AllKNN-CatBoost F1 0,8740, AUC 0,9794.
- DİKKAT: Recall ve precision sütunları yer değiştirmiş görünüyor (RUS ile recall 0,04 / precision 0,91 raporlanmış; alt örnekleme
  gerçekte recall'u artırıp precision'ı düşürür). AUC değerleri olasılıktan değil etiketten hesaplanmış gibi: LR için
  (0,6971 + ~0,9995)/2 = 0,848. F1 simetrik olduğu için karşılaştırmada F1 güvenli.

## [4] Alarfaj et al. 2022 — IEEE Access 10:39700–39715, DOI 10.1109/ACCESS.2022.3166891 (SCIE, açık erişim)
- Veri: Kaggle ULB (metinde yanlışlıkla "Eylül/Ekim 2018" yazıyor; veri 2013). ML: DT (max_depth 4), KNN (k=5), LR (C, RandomizedSearchCV),
  SVM, RF, XGBoost (varsayılan); DL: CNN (14/17/20 katman), baseline. Dengeleme yok (DL için ayrıca alt örneklemeli dengeli veri).
- Tablo 5 (Accuracy % / F1 %): DT 99,93 / 81,05; KNN 99,95 / 85,71; LR 99,91 / 73,56; SVM 99,93 / 77,71; RF 99,92 / 77,27; XGBoost 99,94 / 84,49.
- Özet: önerilen modelde accuracy 99,9, F1 85,71, precision 93, AUC 98 (aynı veri).
- Test bölmesi ve eşik net anlatılmamış; PR-AUC yok.

## [5] Khalid et al. 2024 — Big Data and Cognitive Computing 8(1):6, DOI 10.3390/bdcc8010006 (ESCI + Scopus, MDPI açık erişim)
- Veri: Kaggle ULB. Modeller: SVM, KNN, RF, Bagging, Boosting, LR + iki topluluk (P_M_1, P_M_2). Google Colab.
- Akış: örnekleme (alt örnekleme veya SMOTE) ÖNCE, sonra %80/%20 bölme ("After the sampling process, the subsequent step involved
  splitting the data..."; Algoritma 1: TrainTestSplit(under_sampled_data)). Test seti de dengelenmiş → gerçek dağılımı temsil etmiyor.
- Alt örneklenmiş test: en iyi P_M_2 ve Bagging accuracy %94,73 (8 FP, 2 FN); P/R/F1 ~%94–95. SVM ROC-AUC 0,9846.
- SMOTE'lu test: RF ve Boosting 10 FN, 0 FP; KNN/Bagging accuracy %99,93; LR %94,44 — sonuçlar ~%100'e yakın (sentetik test).
- Karşılaştırmada "yöntemsel uyarı" örneği olarak kullanılacak; sayıları bizimkiyle doğrudan karşılaştırılamaz.

## [6] Ileberi, Sun, Wang 2022 — Journal of Big Data 9:24, DOI 10.1186/s40537-022-00573-8 (SCIE, Springer açık erişim)
- Veri: Kaggle ULB, SMOTE ön işleme aşamasında; min-max ölçekleme; GA (uygunluk: RF doğruluğu) ile 5 özellik vektörü (v1–v5).
  Modeller: RF, DT, ANN, NB, LR (sklearn, Colab). Bölme oranı ve SMOTE'un bölmeden önce/sonra olduğu net değil.
- Tablo 6 (v5) Acc / Recall / Precision / F1: RF 99,98 / 72,56 / 95,34 / 82,41; DT 99,89 / 72,56 / 65,07 / 68,61;
  ANN 99,08 / 77,87 / 12,27 / 21,20; NB 99,44 / 57,52 / 15,85 / 24,85; LR 99,77 / 46,90 / 34,64 / 39,84
- Tablo 7 (tüm özellikler): RF 87,95 / 77,87 / 92,63 / 84,61; DT 96,91 / 76,10 / 71,07 / 73,50; ANN 97,80 / 74,33 / 42,85 / 54,36;
  NB 80,31 / 64,60 / 13,95 / 22,95; LR 93,88 / 60,17 / 62,96 / 61,53
- Tutarsızlık: tüm özelliklerle RF accuracy %87,95 iken precision %92,63 — %0,17 pozitif oranlı veride bu ikisi bir arada olamaz.
- AUC (şekil): v1 için RF 0,96, NB 0,97, LR 0,97; v5 için RF 0,95.
