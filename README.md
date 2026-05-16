# 🏠 House Price Prediction with Linear Regression

# 🏠 Linear Regression ile Ev Fiyat Tahmini

---

# 🇬🇧 English

## 📌 Project Overview

This project predicts house prices using Machine Learning and Linear Regression.

The model analyzes multiple house-related features such as:

* square meters
* room count
* district
* building age
* floor information
* heating type
* sea view
* parking
* elevator
* and more...

The goal of the project is to understand the full Machine Learning workflow from data preprocessing to model evaluation.

---

## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn

---

## 🧹 Data Preprocessing

### Missing Value Handling

* Numerical columns → filled with median
* Categorical columns → filled with mode

### Outlier Cleaning

Extreme price values were removed using the IQR method.

### Encoding

#### Ordinal Encoding

Used for ordered categories:

* room count
* heating type
* tapu type

#### One Hot Encoding

Used for unordered categories:

* district
* house type
* facade
* view

---

## 🧠 Feature Engineering

Additional features created:

* `oda_basina_m2`
* `kat_orani`

These features helped improve model performance.

---

## 📊 Model Evaluation

Metrics used:

* RMSE
* R² Score
* Cross Validation

### Final Results

| Metric           | Result   |
| ---------------- | -------- |
| R² Score         | ~0.96    |
| Cross Validation | ~0.95    |
| RMSE             | ~1.4M TL |

---

## 🔍 Feature Importance Analysis

The project also analyzes which features affect house prices the most.

Main impactful features:

* district
* house size
* duplex
* sea view
* building age

---

## 🚀 Future Improvements

Possible future upgrades:

* Polynomial Regression
* Ridge / Lasso Regression
* Random Forest
* XGBoost
* Pipeline structure

---

## ▶️ Run Project

Install dependencies:

```bash id="0g7j50"
pip install pandas numpy scikit-learn
```

Run project:

```bash id="slh00g"
python guess_the_price_home.py
```

---

# 🇹🇷 Türkçe

## 📌 Proje Özeti

Bu proje, Machine Learning ve Linear Regression kullanarak ev fiyat tahmini yapmaktadır.

Model şu özellikleri analiz eder:

* metrekare
* oda sayısı
* semt
* bina yaşı
* kat bilgisi
* ısıtma tipi
* deniz manzarası
* otopark
* asansör
* ve daha fazlası...

Projenin amacı veri ön işleme aşamasından model değerlendirmeye kadar tüm Machine Learning sürecini öğrenmektir.

---

## ⚙️ Kullanılan Teknolojiler

* Python
* Pandas
* NumPy
* Scikit-learn

---

## 🧹 Veri Ön İşleme

### Eksik Veri İşlemleri

* Sayısal sütunlar → median ile dolduruldu
* Kategorik sütunlar → mode ile dolduruldu

### Outlier Temizleme

Aşırı uç fiyat değerleri IQR yöntemi ile temizlendi.

### Encoding İşlemleri

#### Ordinal Encoding

Sıralama önemli olan kategoriler için:

* oda sayısı
* ısıtma tipi
* tapu tipi

#### One Hot Encoding

Sıralama olmayan kategoriler için:

* semt
* ev tipi
* cephe
* manzara

---

## 🧠 Feature Engineering

Ek özellikler oluşturuldu:

* `oda_basina_m2`
* `kat_orani`

Bu özellikler model performansını artırmaya yardımcı oldu.

---

## 📊 Model Değerlendirme

Kullanılan metrikler:

* RMSE
* R² Score
* Cross Validation

### Final Sonuçlar

| Metrik           | Sonuç    |
| ---------------- | -------- |
| R² Score         | ~0.96    |
| Cross Validation | ~0.95    |
| RMSE             | ~1.4M TL |

---

## 🔍 Feature Importance Analizi

Projede ev fiyatını en çok etkileyen feature’lar analiz edilmiştir.

Öne çıkan feature’lar:

* semt
* ev büyüklüğü
* dubleks olması
* deniz manzarası
* bina yaşı

---

## 🚀 Gelecek Geliştirmeler

İleride eklenebilecek geliştirmeler:

* Polynomial Regression
* Ridge / Lasso Regression
* Random Forest
* XGBoost
* Pipeline yapısı

---

## ▶️ Projeyi Çalıştırma

Gerekli kütüphaneler:

```bash id="yulwkn"
pip install pandas numpy scikit-learn
```

Projeyi çalıştır:

```bash id="rjlwm2"
python guess_the_price_home.py
```

---

# 👨‍💻 Author / Geliştirici

Ahmed Sevindik
