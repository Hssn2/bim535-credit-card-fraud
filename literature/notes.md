# Literatür notları (tam metinden)

Numaralar `references.md` ve `literature.csv` ile aynı (L1–L7). Hepsi SCIE dergileri.

## L1 Ileberi, Sun, Wang 2021 — IEEE Access 9:165286–165294, DOI 10.1109/ACCESS.2021.3134330 (SCIE, açık erişim)
- Veri: Kaggle ULB (284.807, %0,172). Yöntemler: DT, RF, ET, XGB, LR (+SVM anılıyor), SMOTE, AdaBoost; k-katlı CV; sklearn, Colab.
- Akış: SMOTE ÖNCE uygulanıyor, sonra eğitim/test bölmesi (Şekil 1, adım 1-2) → test setinde sentetik sahtekarlıklar var (sızıntı riski).
- Tablo 1 (SMOTE/AdaBoost yok): AC / RC / PR / MCC
  DT 99,91 / 75,57 / 79,83 / 0,78; RF 99,95 / 79,38 / 97,19 / 0,88; ET 99,95 / 78,19 / 96,29 / 0,86;
  XGB 99,90 / 59,39 / 84,04 / 0,71; LR 99,90 / 56,55 / 85,18 / 0,59
- Tablo 2 (SMOTE + AdaBoost): DT 99,67 / 99,00 / 98,79 / 0,98; RF 99,95 / 99,77 / 99,91 / 0,99;
  ET 99,98 / 99,96 / 99,93 / 0,99; XGB 99,98 / 99,97 / 99,92 / 0,99; LR 98,75 / 93,83 / 97,56 / 0,94
- Metinde DT recall 75,75 yazıyor, tabloda 75,57 (küçük tutarsızlık). PR-AUC/F1 raporlanmıyor.

## L2 Alarfaj et al. 2022 — IEEE Access 10:39700–39715, DOI 10.1109/ACCESS.2022.3166891 (SCIE, açık erişim)
- Veri: Kaggle ULB (metinde yanlışlıkla "Eylül/Ekim 2018" yazıyor; veri 2013). ML: DT (max_depth 4), KNN (k=5), LR (C, RandomizedSearchCV),
  SVM, RF, XGBoost (varsayılan); DL: CNN (14/17/20 katman), baseline. Dengeleme yok (DL için ayrıca alt örneklemeli dengeli veri).
- Tablo 5 (Accuracy % / F1 %): DT 99,93 / 81,05; KNN 99,95 / 85,71; LR 99,91 / 73,56; SVM 99,93 / 77,71; RF 99,92 / 77,27; XGBoost 99,94 / 84,49.
- Özet: önerilen modelde accuracy 99,9, F1 85,71, precision 93, AUC 98 (aynı veri).
- Test bölmesi ve eşik net anlatılmamış; PR-AUC yok.

## L3 Ileberi, Sun, Wang 2022 — Journal of Big Data 9:24, DOI 10.1186/s40537-022-00573-8 (SCIE, Springer açık erişim)
- Veri: Kaggle ULB, SMOTE ön işleme aşamasında; min-max ölçekleme; GA (uygunluk: RF doğruluğu) ile 5 özellik vektörü (v1–v5).
  Modeller: RF, DT, ANN, NB, LR (sklearn, Colab). Bölme oranı ve SMOTE'un bölmeden önce/sonra olduğu net değil.
- Tablo 6 (v5) Acc / Recall / Precision / F1: RF 99,98 / 72,56 / 95,34 / 82,41; DT 99,89 / 72,56 / 65,07 / 68,61;
  ANN 99,08 / 77,87 / 12,27 / 21,20; NB 99,44 / 57,52 / 15,85 / 24,85; LR 99,77 / 46,90 / 34,64 / 39,84
- Tablo 7 (tüm özellikler): RF 87,95 / 77,87 / 92,63 / 84,61; DT 96,91 / 76,10 / 71,07 / 73,50; ANN 97,80 / 74,33 / 42,85 / 54,36;
  NB 80,31 / 64,60 / 13,95 / 22,95; LR 93,88 / 60,17 / 62,96 / 61,53
- Tutarsızlık: tüm özelliklerle RF accuracy %87,95 iken precision %92,63 — %0,17 pozitif oranlı veride bu ikisi bir arada olamaz.
- AUC (şekil): v1 için RF 0,96, NB 0,97, LR 0,97; v5 için RF 0,95.

## L4 Hashemi, Mirtaheri, Greco 2023 — IEEE Access 11:3034–3043, DOI 10.1109/ACCESS.2022.3232287 (SCIE, açık erişim)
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

## L5 Salekshahrezaee, Leevy, Khoshgoftaar 2023 — Journal of Big Data 10:6, DOI 10.1186/s40537-023-00684-w (Springer açık erişim)
- Veri: Kaggle ULB. Modeller: RF, XGBoost, LightGBM, CatBoost; örnekleme RUS (1:1…1:50), SMOTE, SMOTE-Tomek; özellik çıkarımı PCA, CAE.
  Stratified 5-katlı CV; F1 varsayılan 0,5 eşiğinde. RUS oranları "orijinal veri setini alt örnekleyerek" elde edilmiş (test katları da etkilenmiş olabilir).
  AUC değerleri (ör. RF 0,886) olasılıktan hesaplanan ROC-AUC için düşük; etiket tabanlı olabilir.
- Tablo 2 (ön işlemesiz) F1 / AUC: RF 0,846 / 0,886; XGBoost 0,840 / 0,883; LightGBM 0,249 / 0,687; CatBoost 0,853 / 0,891
- Tablo 8 (yalnızca SMOTE): RF 0,856 / 0,937; XGBoost 0,815 / 0,937. En iyi genel: RUS 1:50 + LightGBM F1 0,909.

## L6 Leevy, Johnson, Hancock, Khoshgoftaar 2023 — Journal of Big Data 10:58, DOI 10.1186/s40537-023-00738-z (Springer açık erişim)
- Veri: Kaggle ULB; Time çıkarılmış, Amount normalize. %80 eğitim (stratified 5-katlı CV ×10 tekrar), %20 test.
  Eşik eğitimde F-ölçütü/G-mean/MCC/precision'ı en iyileyecek şekilde seçiliyor, testte uygulanıyor — BİZİM YÖNTEMLE AYNI MANTIK.
- Tablo 2 (orijinal oran, CV ortalaması) AUC / AUPRC: CatBoost(d5) 0,9834 / 0,8592; ET(d8) 0,9721 / 0,8092; LR 0,9737 / 0,7586;
  RF(d4) 0,9601 / 0,8067; XGBoost(d1) 0,9775 / 0,8261
- Test, F-ölçütü en iyi eşik (kısıtsız, "F-meas NC"): eşik / recall / precision / F1
  LR 0,0921 / 0,7746 / 0,7827 / 0,7778 (varsayılan 0,5: F1 0,7219)
  RF(d4) 0,3299 / 0,7547 / 0,8550 / 0,7997 (0,5: 0,7832)
  XGBoost(d1) 0,4605 / 0,7739 / 0,8961 / 0,8286 (0,5: 0,8238)
  CatBoost(d5) 0,3541 / 0,8053 / 0,9449 / 0,8687 (0,5: 0,8665)
- Ağaç derinlikleri (Tablo 1) aşırı öğrenmeyi önlemek için ön deneylerle seçilmiş; LR hiperparametreleri değiştirilmemiş.
- MCC (F-meas NC): LR 0,7778; RF 0,8019; XGB 0,8315; CatBoost 0,8717 (PDF'ten doğrulandı).
- Bulgu: RUS AUPRC'yi düşürüyor; en iyi sonuç RUS olmadan + eşik ayarıyla. Bizim LR CV PR-AUC 0,7577 ≈ onların 0,7586.

## L7 Fanai & Abbasimehr 2023 — Expert Systems with Applications 217:119562, DOI 10.1016/j.eswa.2023.119562 (SCIE Q1, Elsevier; erişim kullanıcı hesabıyla)
- Veri: Kaggle ULB (Dal Pozzolo vd. 2014'e atıf). Zaman sıralı holdout: ilk 2/3 eğitim (189.871; 370 sahte), son 1/3 test (94.936; 122 sahte).
- Derin otokodlayıcı (29→22 boyut) + DNN/RNN/CNN-RNN/SVM; hiperparametreler Bayes optimizasyonuyla.
- Tablo 9 (orijinal 29 boyut) Recall / Precision / F1 / AUC-ROC / AUC-PR: DNN 0,7131 / 0,9456 / 0,8131 / 0,8810 / 0,7254;
  RNN 0,6803 / 0,9764 / 0,8019 / 0,8686 / 0,7202; CNN_RNN 0,7213 / 0,9361 / 0,8148 / 0,9095 / 0,7355; SVM 0,7103 / 0,8650 / 0,7800 / 0,8428 / 0,6333
- Otokodlayıcılı: AE-DNN F1 0,8263 (AUC-PR 0,7746); AE-RNN 0,8302; AE-CNN_RNN 0,7377 / 0,9677 / 0,8372 / 0,9217 / 0,7511; AE-SVM 0,8357.
  (Değerler PDF metninden doğrulandı.)
- LR/RF/XGBoost yok; derin öğrenme karşılaştırması için kullanılacak.


## Çıkarılan çalışmalar (MDPI/ESCI; kullanıcı yalnızca güçlü dergiler istedi, Aralık 2026)

### Alfaiz & Fati 2022 — Electronics 11(4):662, DOI 10.3390/electronics11040662 (SCIE, MDPI açık erişim)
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

### Khalid et al. 2024 — Big Data and Cognitive Computing 8(1):6, DOI 10.3390/bdcc8010006 (ESCI + Scopus, MDPI açık erişim)
- Veri: Kaggle ULB. Modeller: SVM, KNN, RF, Bagging, Boosting, LR + iki topluluk (P_M_1, P_M_2). Google Colab.
- Akış: örnekleme (alt örnekleme veya SMOTE) ÖNCE, sonra %80/%20 bölme ("After the sampling process, the subsequent step involved
  splitting the data..."; Algoritma 1: TrainTestSplit(under_sampled_data)). Test seti de dengelenmiş → gerçek dağılımı temsil etmiyor.
- Alt örneklenmiş test: en iyi P_M_2 ve Bagging accuracy %94,73 (8 FP, 2 FN); P/R/F1 ~%94–95. SVM ROC-AUC 0,9846.
- SMOTE'lu test: RF ve Boosting 10 FN, 0 FP; KNN/Bagging accuracy %99,93; LR %94,44 — sonuçlar ~%100'e yakın (sentetik test).
- Karşılaştırmada "yöntemsel uyarı" örneği olarak kullanılacak; sayıları bizimkiyle doğrudan karşılaştırılamaz.

