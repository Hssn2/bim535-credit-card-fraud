# Kaynaklar (IEEE biçimi) — aynı veri setini kullanan indeksli dergi makaleleri

Hepsi tam metinden okundu (notes.md). İndeks bilgisi dergilerin kendi sayfalarından ve JCR kayıtlarından doğrulandı (Aralık 2026).
MDPI/ESCI dergilerindeki iki çalışma (Alfaiz ve Fati 2022; Khalid vd. 2024) daha güçlü dergilerdeki çalışmalarla değiştirildi.

| # | Kaynak | Dergi indeksi |
|---|---|---|
| L1 | E. Ileberi, Y. Sun, and Z. Wang, "Performance evaluation of machine learning methods for credit card fraud detection using SMOTE and AdaBoost," *IEEE Access*, vol. 9, pp. 165286–165294, 2021, doi: 10.1109/ACCESS.2021.3134330. | SCIE, Scopus (JIF 3,6) |
| L2 | F. K. Alarfaj, I. Malik, H. U. Khan, N. Almusallam, M. Ramzan, and M. Ahmed, "Credit card fraud detection using state-of-the-art machine learning and deep learning algorithms," *IEEE Access*, vol. 10, pp. 39700–39715, 2022, doi: 10.1109/ACCESS.2022.3166891. | SCIE, Scopus (JIF 3,6) |
| L3 | E. Ileberi, Y. Sun, and Z. Wang, "A machine learning based credit card fraud detection using the GA algorithm for feature selection," *J. Big Data*, vol. 9, Art. no. 24, 2022, doi: 10.1186/s40537-022-00573-8. | SCIE Q1, Scopus |
| L4 | S. K. Hashemi, S. L. Mirtaheri, and S. Greco, "Fraud detection in banking data by machine learning techniques," *IEEE Access*, vol. 11, pp. 3034–3043, 2023, doi: 10.1109/ACCESS.2022.3232287. | SCIE, Scopus (JIF 3,6) |
| L5 | Z. Salekshahrezaee, J. L. Leevy, and T. M. Khoshgoftaar, "The effect of feature extraction and data sampling on credit card fraud detection," *J. Big Data*, vol. 10, Art. no. 6, 2023, doi: 10.1186/s40537-023-00684-w. | SCIE Q1, Scopus |
| L6 | J. L. Leevy, J. M. Johnson, J. Hancock, and T. M. Khoshgoftaar, "Threshold optimization and random undersampling for imbalanced credit card data," *J. Big Data*, vol. 10, Art. no. 58, 2023, doi: 10.1186/s40537-023-00738-z. | SCIE Q1, Scopus |
| L7 | H. Fanai and H. Abbasimehr, "A novel combined approach based on deep Autoencoder and deep classifiers for credit card fraud detection," *Expert Syst. Appl.*, vol. 217, Art. no. 119562, 2023, doi: 10.1016/j.eswa.2023.119562. | SCIE Q1, Scopus (JIF 7,5) |

Veri setinin kaynağı (atıf için):
- A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, "Calibrating probability with undersampling for unbalanced classification," in *Proc. IEEE Symp. Ser. Comput. Intell. (SSCI)*, Cape Town, South Africa, 2015, pp. 159–166, doi: 10.1109/SSCI.2015.33.

## Karşılaştırmada dikkat edilecekler
- L6 bizim yöntemimize en yakın çalışma: %80/%20 bölme, eğitimde stratified 5-katlı CV, eşik eğitimden seçilip testte uygulanıyor, PR-AUC raporlanıyor.
- L1 Tablo 2: SMOTE eğitim/test bölmesinden ÖNCE uygulanmış → test setinde sentetik örnekler var; F1 ≈ 1,00 gerçek dağılımı yansıtmaz.
- L5: RUS oranları orijinal veri alt örneklenerek elde edilmiş; örneklemenin CV katlarından önce mi sonra mı yapıldığı net değil. Örneklemesiz satırlar karşılaştırılabilir.
- L3: tüm özelliklerle RF için accuracy %87,95 ve precision %92,63 birlikte raporlanmış; %0,17 pozitif oranında bu mümkün değil. Bölme protokolü belirsiz.
- L4: precision/recall formülleri dizgi hatalı yazılmış; tablo değerleri tutarlı. Yalnızca bilgi kazancıyla seçilen 6 özellik kullanılmış.
- L2: veri tarihi "2018" diye yanlış yazılmış (veri 2013); bölme oranı belirtilmemiş.
- L7: zaman sıralı holdout (ilk 2/3 eğitim, son 1/3 test); LR/RF/XGBoost yok, derin öğrenme modelleri var; AUC-PR raporlanıyor (önerilen model 0,751).
