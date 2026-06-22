# 🏠 Guess The Home Price — AI Linear Regression

> **TR:** Makine Öğrenmesi ve Doğrusal Regresyon kullanarak ev fiyatı tahmin eden bir yapay zeka projesi.  
> **EN:** An AI project that predicts house prices using Machine Learning and Linear Regression.

---

## 🌐 Language / Dil

- [🇹🇷 Türkçe](#-türkçe)
- [🇬🇧 English](#-english)

---

# 🇹🇷 Türkçe

## 📌 Proje Hakkında

Bu proje, **Doğrusal Regresyon (Linear Regression)** algoritması kullanarak ev fiyatlarını tahmin etmeye yönelik geliştirilmiş bir Makine Öğrenmesi uygulamasıdır. Proje; veri ön işleme, özellik mühendisliği, model eğitimi ve model değerlendirme adımlarını kapsayan uçtan uca bir ML iş akışını içermektedir.

---

## ✨ Özellikler

- 📐 **Çoklu Değişken Desteği** — Metrekare, oda sayısı, bina yaşı ve daha fazlası
- 🏙️ **İlçe / Konum Bilgisi** — Konuma dayalı fiyat tahmini
- 🌊 **Deniz Manzarası** — Manzara bilgisinin fiyata etkisi
- 🅿️ **Otopark & Asansör** — Bina özellikleri analizi
- 🔥 **Isıtma Tipi** — Doğalgaz, merkezi ısıtma vb.
- 🏢 **Kat Bilgisi** — Daire katının fiyata etkisi
- 📊 **Çapraz Doğrulama** — `cross_val_score` ile güvenilir model değerlendirmesi
- 📈 **Performans Metrikleri** — MSE ve R² skorları
- 🧹 **Özellik Mühendisliği** — Ham veriden anlamlı özellikler üretme

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Açıklama |
|-----------|----------|
| ![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) | Ana programlama dili |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) | Sayısal hesaplama |
| ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white) | Veri manipülasyonu |
| ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white) | ML algoritmaları ve araçları |

---

## 📁 Proje Yapısı

```
Guess-The-home-price-AI--LinearRegression-/
│
├── guess_the_price_home.py   # Ana model dosyası
├── README.md                 # Proje dokümantasyonu
└── data/                     # Veri seti klasörü (varsa)
    └── housing_data.csv
```

---

## ⚙️ Kurulum

### 1. Repoyu Klonla

```bash
git clone https://github.com/kullanici-adi/Guess-The-home-price-AI--LinearRegression-.git
cd Guess-The-home-price-AI--LinearRegression-
```

### 2. Sanal Ortam Oluştur (Önerilir)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Gerekli Kütüphaneleri Yükle

```bash
pip install numpy pandas scikit-learn
```

veya requirements dosyasıyla:

```bash
pip install -r requirements.txt
```

---

## 🚀 Kullanım

```bash
python guess_the_price_home.py
```

### 📋 Örnek Girdi Özellikleri

```python
ev_ozellikleri = {
    "metrekare"    : 120,        # m²
    "oda_sayisi"   : 3,          # oda + salon
    "ilce"         : "Kadıköy",  # konum
    "bina_yasi"    : 5,          # yıl
    "kat"          : 4,          # bulunduğu kat
    "isitma_tipi"  : "dogalgaz", # ısıtma türü
    "deniz_manzara": 1,          # 1: var, 0: yok
    "otopark"      : 1,          # 1: var, 0: yok
    "asansor"      : 1           # 1: var, 0: yok
}
```

### 📊 Örnek Çıktı

```
===========================================
 EV FİYAT TAHMİN SONUCU
===========================================
 Tahmini Fiyat   : 2,450,000 TL
 R² Skoru        : 0.89
 MSE             : 12,500,000
 Cross-Val Skoru : 0.87 (±0.03)
===========================================
```

---

## 📈 Model Değerlendirme

| Metrik | Açıklama |
|--------|----------|
| **R² Skoru** | Modelin varyansı ne kadar açıkladığını gösterir (1'e yakın = iyi) |
| **MSE** | Ortalama Kare Hatası — tahmin hatalarının büyüklüğü |
| **Cross Validation** | K-Fold çapraz doğrulama ile aşırı öğrenme testi |

---

## 🔄 İş Akışı

```
Ham Veri
   ↓
Veri Ön İşleme (Temizlik, Encoding)
   ↓
Özellik Mühendisliği
   ↓
Train / Test Split (%80 / %20)
   ↓
Linear Regression Model Eğitimi
   ↓
Cross Validation
   ↓
Model Değerlendirme (MSE, R²)
   ↓
Fiyat Tahmini
```

---

## 🤝 Katkıda Bulunma

1. Bu repoyu **fork** edin
2. Yeni bir dal oluşturun: `git checkout -b feature/yeni-ozellik`
3. Değişikliklerinizi commit edin: `git commit -m "feat: yeni özellik eklendi"`
4. Dalınıza push edin: `git push origin feature/yeni-ozellik`
5. **Pull Request** açın

---

---

# 🇬🇧 English

## 📌 Project Overview

This project is a Machine Learning application built to predict house prices using the **Linear Regression** algorithm. It covers an end-to-end ML workflow including data preprocessing, feature engineering, model training, and model evaluation.

---

## ✨ Features

- 📐 **Multi-Variable Support** — Square meters, room count, building age, and more
- 🏙️ **District / Location Info** — Location-based price prediction
- 🌊 **Sea View** — Impact of view on price
- 🅿️ **Parking & Elevator** — Building