# BMM4111 — İkinci El Araç: Bir Veri Kümesi, Üç Problem

Balıkesir Üniversitesi BMM4111 Makine Öğrenmesi dönem ödevi. Aynı ikinci el araç ilan verisi üzerinde:

1. **Regresyon** — "Bu aracı satışa koysam ne kadar istemeliyim?" → `selling_price`
2. **Sınıflandırma** — "Bu ilanı galerici mi verdi, bireysel satıcı mı?" → `is_dealer` (Dealer / Individual)
3. **Kümeleme** — fiyat + araç özelliklerinden doğal fiyat segmentleri (KMeans)

Tüm etiketler verideki gerçek kolonlardan gelir; sentetik veri yoktur.

## Veri kümesi

- **CarDekho Vehicle Dataset — `Car details v3.csv`**
  Kaggle: <https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho>
- Hindistan ikinci el araç ilanları, fiyatlar INR. Ham hali 8128 gözlem × 13 kolon.
  `data/raw/car_details_v3.csv` (sha256 `1b2a30b2…deaadadb`).
- Uygunluk: ≥1000 gözlem, ≥8 özellik, kategorik (fuel, seller_type, transmission, owner, marka/model)
  + sayısal (year, km_driven, mileage, engine, max_power, seats) özellikler, sürekli fiyat alanı.

Temizleme (gerekçeleri `outputs/tables/data_cleaning_log.csv`): 1202 birebir tekrar ve 19 özellik-uzayı
kopyası silindi, 2 tutarsız km kaydı (1.5M / 2.36M km) atıldı, birimler ayrıştırıldı, `torque` (karışık
format) çıkarıldı, `name` → `brand` + `model`, `year` → `vehicle_age = 2020 − year`,
`is_dealer = seller_type != Individual`. Son hali **6905 araç, 12 özellik**.

## Kurulum ve çalıştırma

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Tüm deneyleri baştan çalıştırır, outputs/ altını yeniden üretir (~3 dk, 8 çekirdek)
jupyter nbconvert --to notebook --execute --inplace notebooks/bmm4111_used_car_ml.ipynb

# Hızlı sanity testleri
python -m unittest discover tests
```

Colab: [Open in Colab](https://colab.research.google.com/github/Zwannfrederick/PiyasaAra-TespitSistemi/blob/main/notebooks/bmm4111_used_car_ml.ipynb) bağlantısıyla defteri açıp **Runtime → Run all** çalıştırın (ilk hücre repoyu otomatik klonlar).

## Proje yapısı

```
data/raw/car_details_v3.csv      ham veri
notebooks/bmm4111_used_car_ml.ipynb   ana akış + yorumlar (çıktılar kayıtlı)
src/config.py          seed, yollar, özellik listeleri, kaydetme yardımcıları
src/data.py            yükleme, temizleme, EDA, ortak ColumnTransformer
src/regression.py      regresyon modelleri, CV, metrikler, grafikler
src/classification.py  galerici/bireysel sınıflandırma, eşik ayarı, şüpheli ilan listesi
src/leakage.py         hedef/kopya kontrolleri ve fiyat ablation'ı
src/clustering.py      KMeans, k seçimi, fiyat segmenti profilleri, PCA görselleştirme
tests/test_sanity.py   unittest sanity kontrolleri
outputs/tables, outputs/figures   tüm sonuç tabloları ve grafikler
```

## Yöntem

**Ortak ön işleme** (`src/data.py::build_preprocessor`, hep `Pipeline` içinde): sayısal → median imputer +
`StandardScaler`; `km_driven` (sınıflandırma ve kümelemede `selling_price` da) → log1p + scaler; kategorik →
most_frequent + `OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")`.
`remainder="drop"` sayesinde yalnız beyaz listedeki kolonlar modele girer.

**Regresyon:** 80/20 split, 5-fold CV (RMSE) yalnız train'de. `DummyRegressor(mean)`, `RandomForestRegressor`,
`MLPRegressor` [(64,) / (128, 64) × alpha 1e-4 / 1e-2]. Hedef standartlaştırılmış log(fiyat).

**Sınıflandırma:** `is_dealer` = Dealer + Trustmark Dealer (%10.3) vs Individual. X = 11 araç özelliği
(`seller_type` hariç) + `selling_price`. Stratified 80/20, `StratifiedKFold(5)`. `GridSearchCV` ölçütü PR-AUC;
ardından karar eşiği `TunedThresholdClassifierCV` ile Dealer-F1 için yine yalnız train CV'de seçilir.
`DummyClassifier`, `RandomForestClassifier(class_weight="balanced")`, `MLPClassifier` [(64,) / (128, 64) × alpha].

**Kümeleme:** log `selling_price`, `vehicle_age`, log `km_driven`, `engine`, `max_power`, `mileage`, `seats` →
impute + scale → KMeans (k = 2..8, inertia + silhouette). Kümeler medyan fiyata göre sıralanır.

## Sonuçlar (seed 42; iki ayrı çalıştırmada birebir aynı)

### Regresyon (train / test)

| Model | CV RMSE (bin INR) | MAE | RMSE | R² | MAPE % |
|---|---|---|---|---|---|
| Baseline (mean) | 531 ± 35 | 296 / 285 | 532 / 471 | 0.000 / −0.003 | 105 / 116 |
| RandomForest | 173 ± 40 | 31 / 73 | 74 / 136 | 0.981 / 0.916 | 6.3 / 17.6 |
| **MLP (128,64)** (CV seçimi) | **145 ± 16** | 57 / 74 | 104 / 162 | 0.962 / 0.882 | 12.9 / 17.0 |

CV MLP'yi seçti; testte RF RMSE'de daha iyi. Seçim testten önce sabitlendiği için değiştirilmedi.

### Sınıflandırma (test; PR-AUC şans seviyesi = Dealer oranı ≈ 0.10)

| Model | CV PR-AUC | PR-AUC train / test | Dealer-F1 train / test | Eşik | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Baseline (most_frequent) | 0.102 | 0.102 / 0.103 | 0 / 0 | — | 0.897 | 0 | 0 | 0.473 |
| **RandomForest** (CV seçimi) | **0.364 ± 0.015** | 0.553 / 0.385 | 0.516 / 0.386 | 0.54 | 0.804 | 0.285 | 0.599 | 0.635 |
| MLP (64,) | 0.313 ± 0.023 | 0.346 / 0.322 | 0.358 / 0.324 | 0.17 | 0.825 | 0.269 | 0.408 | 0.612 |

RF: 142 galeri ilanının 85'i yakalanıyor, 1239 bireysel ilanın 213'ü işaretleniyor. Model tek başına karar
için değil, inceleme kuyruğunu önceliklendirmek için uygun.

### Leakage / sanity

| Kontrol | Sonuç |
|---|---|
| `is_dealer` / `seller_type` modele girdi mi? | Hayır (12 girdi kolonu) |
| Test özellik vektörü train'de birebir var mı? | 0 / 1381 |
| Fiyat ablation (train CV PR-AUC): full / fiyatsız / yalnız fiyat | RF 0.364 / 0.361 / 0.268 — MLP 0.313 / 0.335 / 0.136 |

Fiyatın bilgisi büyük ölçüde marka/model/yaş/güç tarafından zaten taşınıyor; sonuç fiyata yaslanmıyor.

### Kümeleme

Silhouette en yüksek k = 2 (0.400, yalnız MUV / diğerleri), dirsek k = 3; k ≥ 3 içinde silhouette en yüksek
k = 4 (0.289) ve yalnız k = 4 ayrı premium segment çıkarıyor → **k = 4**.

| Küme | % | Medyan fiyat | Yaş | km | cc | bhp | Koltuk | Otomatik % | Galeri % |
|---|---|---|---|---|---|---|---|---|---|
| 0 Ucuz: eski / çok km kompakt | 32.7 | 195k | 10 | 90k | 1199 | 69 | 5 | 2 | 4 |
| 1 Orta: yeni / az km kompakt | 48.2 | 520k | 4 | 45k | 1248 | 82 | 5 | 7 | 13 |
| 2 Orta: dizel aile-ticari MUV | 11.8 | 525k | 7 | 110k | 2494 | 102 | 7 | 3 | 4 |
| 3 Premium: güçlü / otomatik | 7.4 | 1.39M | 4 | 50k | 2179 | 159 | 5 | 55 | 31 |

## Leakage önlemleri

- Preprocessing yalnız train'de (CV'de her fold'un train kısmında) fit edilir — `Pipeline` + `ColumnTransformer`.
- Sınıflandırmada hedefin kaynağı `seller_type` X'ten çıkarıldı (testle doğrulanır); regresyon tahmini başka görevde kullanılmaz.
- Görevler arası: sınıflandırmada fiyat, regresyonda `seller_type` özellik; hoca bu çaprazlamayı kabul etti.
- Tekrar eden kayıtlar split'ten önce silindi.
- Model seçimi ve karar eşiği yalnız train CV; test yalnız son değerlendirmede.
- `SEED = 42` her yerde; BLAS thread = 1.

## Bilinen sınırlamalar

- Sınıflandırma sinyali sınırlı: veride satıcı davranışı (ilan sayısı, açıklama, fotoğraf) yok; etiket beyan
  edilmiş satıcı tipi, yani gizli galericiler Individual içinde etiket gürültüsü olarak kalır.
- RF'de belirgin aşırı uyum (train PR-AUC 0.553 / test 0.385).
- Veri 2020 öncesi Hindistan pazarı; INR fiyatlar başka pazara genellenemez.
- `mileage` CNG/LPG için km/kg, diğerleri için kmpl (fuel kolonu bağlamı taşır).
- RMSE birkaç lüks araca duyarlı; regresyonda CV ve test sıralaması farklı çıktı.

## Lisans

Tüm Hakları Saklıdır (All Rights Reserved) — Copyright © 2026 Zwannfrederick. Yalnızca BMM4111 ders değerlendirmesi kapsamında incelenebilir ve çalıştırılabilir; izinsiz kopyalanması, değiştirilmesi, paylaşılması veya başka bir ödev/proje olarak sunulması yasaktır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
