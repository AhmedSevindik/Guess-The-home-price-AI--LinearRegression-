import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (
    cross_val_score,
    train_test_split
)

# ==================================================
# EV FİYAT TAHMİN MODELİ
# Linear Regression + Feature Engineering
# ==================================================


# ==================================================
# VERİ SETİNİ OKUMA
# ==================================================

df = pd.read_csv(
    "ev_fiyatlari.csv",
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# VERİ SETİ İNCELEME
# ==================================================

print("\nİlk 5 Satır")
print(df.head())

print("\nVeri Tipleri")
print(df.dtypes)

print("\nEksik Veri Kontrolü")
print(df.isnull().sum())

print("\nBenzersiz Değer Sayıları")
print(df.nunique())


# ==================================================
# EKSİK VERİ TEMİZLEME
# ==================================================

numeric_columns = [
    "metrekare",
    "dubleks",
    "bina_yasi",
    "kat_numarasi",
    "banyo_sayisi",
    "balkon_sayisi",
    "otopark",
    "asansor",
    "toplam_kat"
]

categorical_columns = [
    "semt",
    "tip",
    "oda",
    "tapu",
    "isitma",
    "cephe",
    "manzara"
]


# Sayısal kolonlar → median
for column in numeric_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )


# Kategorik kolonlar → mode
for column in categorical_columns:
    df[column] = df[column].fillna(
        df[column].mode()[0]
    )


# Label null silme
df = df.dropna(subset=["fiyat"])


# ==================================================
# OUTLIER TEMİZLEME
# ==================================================

Q1 = df["fiyat"].quantile(0.25)
Q3 = df["fiyat"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR


df = df[
    (df["fiyat"] >= lower_limit) &
    (df["fiyat"] <= upper_limit)
]


# ==================================================
# KATEGORİK VERİ SAYISALLAŞTIRMA
# ==================================================

# Sıralı kategoriler
oda_order = [
    "1+1",
    "2+1",
    "3+1",
    "4+1",
    "5+1"
]

tapu_order = [
    "arsa_tapusu",
    "kat_irtifaki",
    "kat_mulkiyeti"
]

isitma_order = [
    "merkezi",
    "kombi",
    "yerden_isitma"
]


df["oda"] = df["oda"].map({
    value: index
    for index, value in enumerate(oda_order)
})

df["tapu"] = df["tapu"].map({
    value: index
    for index, value in enumerate(tapu_order)
})

df["isitma"] = df["isitma"].map({
    value: index
    for index, value in enumerate(isitma_order)
})


# One Hot Encoding
df = pd.get_dummies(
    df,
    columns=[
        "semt",
        "tip",
        "cephe",
        "manzara"
    ],
    drop_first=True
)


# ==================================================
# FEATURE ENGINEERING
# ==================================================

df["oda_basina_m2"] = (
    df["metrekare"] /
    (df["oda"] + 1)
)

df["kat_orani"] = (
    df["kat_numarasi"] /
    df["toplam_kat"]
)


# ==================================================
# FEATURE / LABEL AYIRMA
# ==================================================

# Log transform
y = np.log(df["fiyat"])

# Feature
X = df.drop(columns=["fiyat"])


print("\nFeature Sütunları")
print(X.columns.tolist())

print("\nFeature Boyutu")
print(X.shape)


# ==================================================
# TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==================================================
# MODEL EĞİTME
# ==================================================

model = LinearRegression()

model.fit(X_train, y_train)


# ==================================================
# FEATURE IMPORTANCE
# ==================================================

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Katsayi": model.coef_
})

importance_df["Mutlak"] = abs(
    importance_df["Katsayi"]
)

importance_df = importance_df.sort_values(
    by="Mutlak",
    ascending=False
)

print("\nFeature Importance")
print(importance_df)


# ==================================================
# TAHMİN
# ==================================================

y_pred_log = model.predict(X_test)

# Log dönüşünü geri aç
y_pred = np.exp(y_pred_log)

y_true = np.exp(y_test)


# ==================================================
# MODEL DEĞERLENDİRME
# ==================================================

rmse = np.sqrt(
    mean_squared_error(y_true, y_pred)
)

r2 = r2_score(
    y_test,
    y_pred_log
)

print(f"\nRMSE : {rmse:,.0f} TL")
print(f"R²   : {r2:.4f}")


# ==================================================
# CROSS VALIDATION
# ==================================================

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\nCross Validation Scores")
print(scores)

print("\nCross Validation Ortalama")
print(scores.mean())


# ==================================================
# HATA ANALİZİ
# ==================================================

errors = y_true - y_pred

error_df = pd.DataFrame({
    "Gercek": y_true,
    "Tahmin": y_pred,
    "Hata": errors
})

error_df["Mutlak_Hata"] = abs(
    error_df["Hata"]
)

print("\nİlk 20 Tahmin")
print(error_df.head(20))

print("\nEn Büyük Hatalar")
print(
    error_df.sort_values(
        by="Mutlak_Hata",
        ascending=False
    ).head(10)
)


# ==================================================
# PROBLEMLİ SATIRLAR ANALİZİ
# ==================================================

problemli_satirlar = [
    310,
    952,
    585,
    277,
    551
]

print("\nProblemli Satırlar")
print(df.loc[problemli_satirlar])