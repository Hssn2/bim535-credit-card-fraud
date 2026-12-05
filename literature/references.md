# Kaynaklar (IEEE biçimi) — aynı veri setini kullanan indeksli çalışmalar

Hepsi tam metinden okundu (notes.md). İndeks bilgisi dergilerin kendi sayfalarından doğrulandı (Aralık 2026).

| # | Kaynak | Dergi indeksi |
|---|---|---|
| L1 | E. Ileberi, Y. Sun, and Z. Wang, "Performance evaluation of machine learning methods for credit card fraud detection using SMOTE and AdaBoost," *IEEE Access*, vol. 9, pp. 165286–165294, 2021, doi: 10.1109/ACCESS.2021.3134330. | SCIE, Scopus |
| L2 | S. K. Hashemi, S. L. Mirtaheri, and S. Greco, "Fraud detection in banking data by machine learning techniques," *IEEE Access*, vol. 11, pp. 3034–3043, 2023, doi: 10.1109/ACCESS.2022.3232287. | SCIE, Scopus |
| L3 | N. S. Alfaiz and S. M. Fati, "Enhanced credit card fraud detection model using machine learning," *Electronics*, vol. 11, no. 4, Art. no. 662, 2022, doi: 10.3390/electronics11040662. | SCIE, Scopus |
| L4 | F. K. Alarfaj, I. Malik, H. U. Khan, N. Almusallam, M. Ramzan, and M. Ahmed, "Credit card fraud detection using state-of-the-art machine learning and deep learning algorithms," *IEEE Access*, vol. 10, pp. 39700–39715, 2022, doi: 10.1109/ACCESS.2022.3166891. | SCIE, Scopus |
| L5 | A. R. Khalid, N. Owoh, O. Uthmani, M. Ashawa, J. Osamor, and J. Adejoh, "Enhancing credit card fraud detection: An ensemble machine learning approach," *Big Data Cogn. Comput.*, vol. 8, no. 1, Art. no. 6, 2024, doi: 10.3390/bdcc8010006. | ESCI, Scopus |
| L6 | E. Ileberi, Y. Sun, and Z. Wang, "A machine learning based credit card fraud detection using the GA algorithm for feature selection," *J. Big Data*, vol. 9, Art. no. 24, 2022, doi: 10.1186/s40537-022-00573-8. | Web of Science (JIF), Scopus |

Veri setinin kaynağı (atıf için):
- A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, "Calibrating probability with undersampling for unbalanced classification," in *Proc. IEEE Symp. Ser. Comput. Intell. (SSCI)*, Cape Town, South Africa, 2015, pp. 159–166, doi: 10.1109/SSCI.2015.33.

## Karşılaştırmada dikkat edilecekler
- L1 Tablo 2 ve L5: yeniden örnekleme bölmeden ÖNCE yapılmış → test setinde sentetik/dengelenmiş örnekler var; değerler gerçek dağılımı yansıtmaz.
- L3: precision ve recall sütunları yer değiştirmiş görünüyor (RUS ile recall 0,04 / precision 0,91); AUC etiketten hesaplanmış gibi. F1 simetrik olduğu için F1 karşılaştırılabilir.
- L6: tüm özelliklerle RF için accuracy %87,95 ve precision %92,63 birlikte raporlanmış; %0,17 pozitif oranında bu mümkün değil.
- L2: precision/recall formülleri dizgi hatalı yazılmış; tablo değerleri tutarlı. PR-AUC raporlayan tek çalışma (en iyi 0,7922).
- L4: veri tarihi "2018" diye yanlış yazılmış (veri 2013); bölme oranı belirtilmemiş.
