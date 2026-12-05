# Kredi Kartı Sahtekarlığı Tespitinde Makine Öğrenmesi Yöntemlerinin Karşılaştırılması

BİM 535 Makineli Öğrenme (Erciyes Üniversitesi, Bilgisayar Mühendisliği A.B.D.) final uygulama ödevi.

Kaggle kredi kartı sahtekarlığı veri setinde Lojistik Regresyon, Random Forest ve XGBoost; dört sınıf dengesizliği stratejisi (yok, sınıf ağırlığı, SMOTE, rastgele alt örnekleme) ve Optuna ile hiperparametre ayarı altında karşılaştırılır. Ana metrik PR-AUC'dir.

> **Random Forest uygulaması.** Random Forest, XGBoost'un rastgele orman modu ile
> (`num_parallel_tree`, tek tur, satır ve düğüm başına sütun örneklemesi,
> histogram tabanlı bölünme) eğitilir. Derin ağaçlarda GPU çok çekirdekli CPU'dan
> yavaş kaldığı için RF CPU'da çalışır (süreler `fig18`). `base_score=0,5` ile yaprak değerleri yapraktaki sahtekarlık oranına
> doğrusal bağlıdır ve ağaçların ortalaması alınır; bölünme ölçütü varyans
> azalmasıdır. Olasılık, klasik RF'deki gibi ağaçların yaprak oranlarının
> ortalamasıdır (`src/models.py`, `XGBRandomForest`). scikit-learn
> `RandomForestClassifier` ile alınan ilk taban sonuçlar karşılaştırma için
> `outputs/tables/baseline_*_rf_sklearn.csv` dosyalarında duruyor; onunla tek
> Optuna denemesi 30 dakikayı aşabildiği için ayarda bu sürüm kullanıldı.

## Veri seti

- Kaynak: [Credit Card Fraud Detection (Kaggle, mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Eylül 2013, Avrupalı kart sahiplerinin iki günlük işlemleri: 284.807 işlem, 492 sahtekarlık (%0,17)
- V1–V28 PCA bileşenleri, `Time`, `Amount`, `Class` (1 = sahtekarlık)
- Lisans: Open Database License (DbCL v1.0)

Veri boyutu (150 MB) nedeniyle repoda yoktur. Kaggle'dan indirip `data/creditcard.csv` olarak koyun.
Kullanılan dosyanın SHA-256 özeti: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

## Kurulum

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

XGBoost, NVIDIA GPU ve CUDA sürücüsü varsa GPU'da çalışır; yoksa CPU'ya düşer.

## Çalıştırma

Notebook'ları sırayla çalıştırın. Her biri grafiklerini `outputs/figures/` altına PNG (300 dpi) ve PDF, tablolarını `outputs/tables/` altına CSV olarak kaydeder.

| Notebook | İçerik |
| --- | --- |
| `01_eda.ipynb` | Keşifsel veri analizi (grafik 1–6) |
| `02_baseline.ipynb` | 3 model × 4 strateji taban deneyleri |
| `03_tuning.ipynb` | Optuna ile hiperparametre ayarı |
| `04_evaluation.ipynb` | Test değerlendirmesi, eşik ayarı, SHAP |

Ağır hesaplamalar komut satırından çalışır, notebook'lar sonuçlarını okur:

```bash
python -m src.baseline     # 3 model × 4 strateji, 5 katlı CV
python -m src.tuning       # Optuna: LR 100, XGBoost 100, RF 100 deneme
python -m src.benchmark    # en iyi ayarlarla eğitim süresi, RF ve XGBoost CPU ve GPU
```

`src.tuning` yarıda kesilirse aynı komut kaldığı yerden devam eder (`outputs/optuna.db`). Tek model için `--model XGB`, süre sınırı için `--timeout 3600` verilebilir.

## Deney tasarımı

1. Yinelenen 1.081 satır silinir; stratified %80 eğitim / %20 test bölmesi (`random_state=42`).
2. `Time` ve `Amount` RobustScaler ile ölçeklenir.
3. SMOTE ve alt örnekleme yalnızca eğitim katlarında, `imblearn.Pipeline` içinde uygulanır (veri sızıntısı yok).
4. 5 katlı stratified çapraz doğrulama; ana metrik PR-AUC (average precision).
5. Optuna (TPE, MedianPruner) her model için dengesizlik stratejisini (yok, sınıf ağırlığı, SMOTE) ve model hiperparametrelerini birlikte arar. Alt örnekleme taban deneylerde her modelde PR-AUC'yi düşürdüğü için aramaya alınmadı.
6. Karar eşiği, en iyi ayarın kat dışı (OOF) tahminlerinden F1'i en yüksek yapacak şekilde seçilir.
7. Test seti yalnızca en son, bir kez kullanılır.

## Sonuçlar

Test seti (56.746 işlem, 95 sahtekarlık); eşik eğitimdeki kat dışı tahminlerden F1'e göre seçildi; köşeli parantez 1.000 bootstrap ile %95 güven aralığı.

| Model | Dengeleme | CV PR-AUC | Test PR-AUC | Test F1 | Yakalanan / yanlış alarm |
|---|---|---|---|---|---|
| Lojistik Regresyon | yok | 0,758 | 0,700 [0,601–0,797] | 0,791 | 72 / 15 |
| Random Forest (XGB-RF) | SMOTE | 0,859 | 0,825 [0,750–0,896] | 0,840 | 71 / 3 |
| XGBoost | SMOTE | 0,857 | 0,819 [0,741–0,892] | 0,864 | 73 / 1 |

Random Forest ile XGBoost arasındaki PR-AUC farkı anlamlı değil (eşleştirilmiş bootstrap: +0,006 [−0,009; 0,022]); ikisi de Lojistik Regresyondan anlamlı biçimde iyi. Eğitim süresi (RTX 3080, Ryzen 5 5600X): XGBoost GPU'da 2,5 sn, CPU'da 7,1 sn; derin ağaçlı Random Forest CPU'da 27,5 sn, GPU'da 88,6 sn. Ayrıntılar: `notebooks/03_tuning.ipynb`, `notebooks/04_evaluation.ipynb`.

## Klasör yapısı

```text
data/           creditcard.csv (Kaggle'dan indirilir)
notebooks/      01–04 notebook'ları
src/            config, veri, model, değerlendirme ve grafik kodu
outputs/
  figures/      grafikler (png + pdf)
  tables/       sonuç tabloları (csv)
```

## Kontrol deneyleri

`python -m src.extra_experiments` hakem eleştirilerine yanıt olarak eklenen üç deneyi çalıştırır: SMOTE'un bölmeden önce uygulandığı sızıntılı düzen, Leevy vd. (2023) sığ ağaç ayarları ve beş tohumla yeniden eğitim. Sonuçlar `outputs/tables/extra_*.csv` ve `extra_analysis.json` dosyalarına yazılır.

## Yapay zeka kullanımı

Çalışmanın hazırlanmasında Anthropic'in Claude yapay zekâ asistanından (Kasım–Aralık 2026) yararlanılmıştır. Asistan; deney, analiz ve şekil kodlarının yazılmasında, makalelerin taranması ve ilgili sonuçların özetlenmesinde, bildiri metninin taslağının hazırlanmasında ve dil yönünden düzenlenmesinde kullanılmıştır. Konu, karşılaştırılan yöntemler ve dengeleme seçenekleri yazar tarafından belirlenmiştir. Hiperparametre araması ve son modellerin eğitimi yazarın bilgisayarında yapılmıştır. İçerikten yazar sorumludur.
