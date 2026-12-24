# Steam Oyunlarında Ticari Başarı Tahmini — Uçtan Uca Tablo Verisi ML Projesi

Bir oyunun **Steam'de çıkmadan önce bilinebilecek bilgilerine** (fiyat, tür, kategoriler, desteklenen
diller, platformlar, yayıncı, mağaza sayfası) bakarak **ticari olarak başarılı olup olmayacağını**
(≥ 50.000 tahmini sahip) tahmin eden bir ikili sınıflandırma projesi.

*Tabular Data Analysis & Classification Project* kapsamında hazırlanmıştır.

## Sonuçlar (test seti, 12.957 oyun)

| Model | Macro F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| Perceptron (baseline) | 0.687 | 0.782 | 0.456 |
| **XGBoost (Optuna)** | **0.710** | **0.819** | **0.517** |
| TabNet | 0.693 | 0.783 | 0.457 |

Rastgele bir modelin PR-AUC'si 0.122'dir (başarılı oyun oranı). En iyi model başarılı oyunların
%52'sini yakalıyor; "başarılı" dediği oyunların %47'si gerçekten başarılı, yani rastgele seçimden
yaklaşık 3.9 kat daha isabetli. TabNet, iyi kurulmuş doğrusal baseline'ı geçemedi.

**Güvenilirlik:** Sonuçlar 19 yaygın veri bilimi tuzağına karşı test edildi (Notebook 07). Öne çıkanlar:
- **Seçimlerde test seti yok:** Tüm seçimler test seti dışındaki veriyle yapıldı. CV ve test skorları tutarlı (0.503'e karşı 0.517).
- **Zamansal doğrulama:** 2017-2022 ile eğitip 2022-2024'te test edince ROC-AUC 0.792 çıktı (aynı boyutta rastgele ayrımda 0.815). Rastgele ayrım bu kadar iyimser.
- **Etiket belirsizliği:** Hataların %42'si, 50.000 eşiğine komşu ve etiketi belirsiz iki sahip aralığında yoğunlaşıyor.

## Veri

[Steam Games Dataset (Kaggle, fronkongames)](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset).
Ham veride 154.221 oyun ve 46 sütun var. Temizlik sonrası **64.785 oyun** kaldı: 13 Haziran 2017
(Steam Direct) ile 1 Haziran 2024 arasında çıkanlar. Sınıf dağılımı **1:7.2**.

Ham veri boyutu nedeniyle repoda yoktur. İndirmek için:

```python
import shutil
import kagglehub

path = kagglehub.dataset_download("fronkongames/steam-games-dataset")
shutil.copy(f"{path}/games.csv", "games.csv")   # proje köküne
```

Kaggle hesabı ve API anahtarı gerekir ([kagglehub kurulumu](https://github.com/Kaggle/kagglehub)).
`games.csv` hiçbir adımda değiştirilmez.

## Kurulum ve çalıştırma

Python 3.10 ile test edilmiştir. XGBoost, CTGAN ve TabNet varsa NVIDIA GPU kullanır; GPU yoksa CPU'da
çalışır, ama daha yavaştır.

```bash
pip install -r requirements.txt
```

Notebook'lar **sırayla** çalıştırılmalıdır; her biri bir öncekinin çıktılarını kullanır:

| # | Notebook | İçerik | Süre* |
|---|---|---|---|
| 01 | `01_veri_genel_bakis` | Keşifsel analiz: boyut, tipler, eksikler, dağılımlar | ~1 dk |
| 02 | `02_veri_temizleme` | Zaman penceresi, sızıntılı sütunların atılması, satır bazlı özellikler, hedef | ~1 dk |
| 03 | `03_ozellik_mvi_scaling` | Train/test ayrımı, özellikler (train'den), eksiklik enjeksiyonu, Medyan/KNN/MICE, VIF, scaler karşılaştırması | ~5 dk |
| 04 | `04_sentetik_veri` | SMOTE vs. CTGAN: fidelity, TSTR/TRTR, augmentation, DCR | ~22 dk |
| 05 | `05_modeller` | Perceptron (GridSearchCV) ve XGBoost (Optuna, 40 deneme) | ~12 dk |
| 06 | `06_tabnet_ve_karsilastirma` | TabNet (4 mimari), zorunlu grafikler, final karşılaştırma | ~5 dk |
| 07 | `07_guvenilirlik_analizi` | 19 tuzak: zamansal doğrulama, drift, etiket gürültüsü, Simpson, p-hacking | ~10 dk |

\* RTX 4050 Laptop GPU ile. CTGAN ve TabNet modelleri `models/` klasörüne kaydedilir; tekrar
çalıştırmada eğitim atlanır.

Komut satırından tümü:

```bash
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

## Proje yapısı

```
├── 01-07_*.ipynb          # Analiz notebook'ları (açıklamalı markdown + çıktılar)
├── src/
│   └── pipeline.py        # Veriden öğrenen ortak sınıflar (FeatureBuilder, imputer'lar,
│                          # LogRobustScaler, eksiklik enjeksiyonu); 03 ve 07 aynı kodu kullanır
├── figures/               # Tüm grafikler (zorunlu 6 grafik dahil)
├── requirements.txt
├── data/processed/        # Ara çıktılar (git'te yok, notebook'lar üretir)
└── models/                # Eğitilmiş modeller (git'te yok, notebook'lar üretir)
```

## Zorunlu grafikler

| # | Grafik | Dosya |
|---|---|---|
| 1 | Missingness heatmap / dendrogram | `figures/01a_*`, `01b_*`, `01c_*` |
| 2 | Gerçek vs. sentetik dağılımlar (KDE) | `figures/02a_real_vs_synthetic_kde.png`, `02b_*` |
| 3 | Korelasyon farkı matrisi | `figures/03_correlation_difference.png` |
| 4 | TabNet maskeleri + GBDT özellik önemi | `figures/06b_*`, `06c_*` |
| 5 | ROC ve PR eğrileri (3 model) | `figures/06d_roc_pr_curves.png` |
| 6 | Normalize confusion matrix grid | `figures/06e_confusion_matrix_grid.png` |

## Temel tasarım kararları

- **Sızıntı önleme:** Satış sonrası oluşan sütunlar (yorumlar, oynanma süresi, eşzamanlı oyuncu,
  DLC sayısı, indirim, Trading Cards kategorisi) atıldı. Veri genelinden öğrenilen her şey (tür
  sözlükleri, stüdyo sayımları, doldurma, encoding, scaling) **sadece train'e fit** edildi.
- **Veri toplama izleri:** Fragman sayısı sadece yeniden taranan satırlarda dolu olduğu için atıldı. `Price`
  o günkü indirimli fiyat olduğu için liste fiyatına çevrildi (bilinen satırlarda %99.8 doğru).
- **Zaman penceresi:** Steam Direct öncesi oyunlar (Greenlight elemesi → survivorship bias) ve
  Haziran 2024 sonrası oyunlar (sahip sayısı henüz olgunlaşmamış) çıkarıldı.
- **Seçimlerde test seti yok:** Doldurma yöntemi train'de, scaler ve hiperparametreler CV ile,
  sentetik veri kararları train'den ayrılan bir doğrulama setinde seçildi.
- **Metrikler:** Dengesiz veri nedeniyle accuracy yerine PR-AUC (ana metrik), ROC-AUC, Macro ve Weighted F1.
- **Karar eşikleri:** Out-of-fold tahminlerden veya doğrulama setinden seçildi.

## Sınırlılıklar

- Etiketler SteamSpy'ın yorum sayısına dayalı **tahminleridir**; 50.000 eşiğine yakın oyunların
  etiketi belirsizdir.
- Özellikler Aralık 2026 anlık görüntüsüne aittir; dil sayısı, başarımlar ve kategoriler çıkıştan sonra
  güncellenmiş olabilir.
- Mağazadan kaldırılan oyunlar veride yoktur; raporlanan başarı oranı bir üst sınırdır.
- Rastgele train/test ayrımı sonuçları gerçek kullanım için hafif iyimserdir (bkz. Notebook 07 §2).
- Özellik önemleri ve ilişkiler **nedensel değil, ilişkiseldir**.

## Ekip ve roller

| Rol | Sorumluluk | Notebook'lar |
|---|---|---|
| Deniz Eldeniz | Veri kalitesi, MVI, scaling, sentetik veri, sözlü sunum | 01-04, 07 |
| Aysima Bozoğlu | Perceptron, GBDT, Optuna, CV, kod savunması | 05 |
| Elif Nur Yaygın | TabNet ve tüm diagnostik grafikler, kod savunması | 06 |

## Yapay zeka kullanımı

Bu projede kod yazımı, hata düzeltme ve metin düzenlemede Claude'dan (Anthropic) yardım alınmıştır.
