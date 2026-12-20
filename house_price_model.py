"""Leakage-safe training and evaluation for the bundled housing dataset."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
TARGET = "fiyat"
NUMERIC = [
    "metrekare", "dubleks", "bina_yasi", "kat_numarasi", "toplam_kat",
    "banyo_sayisi", "balkon_sayisi", "otopark", "asansor",
]
CATEGORICAL = ["semt", "tip", "oda", "tapu", "isitma", "cephe", "manzara"]
FEATURES = NUMERIC + CATEGORICAL
DERIVED = ["oda_basina_m2", "kat_orani"]
BINARY = {"dubleks", "otopark", "asansor"}
POSITIVE = {"metrekare", "toplam_kat"}
MODEL_SCHEMA_VERSION = 1


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw feature schema without learning any dataset statistics."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("At least one property is required.")
    if frame.columns.has_duplicates or set(frame.columns) != set(FEATURES):
        missing = sorted(set(FEATURES) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(FEATURES))
        raise ValueError(f"Invalid feature schema; missing={missing}, extra={extra}.")
    clean = frame.loc[:, FEATURES].copy()
    for field in NUMERIC:
        try:
            values = pd.to_numeric(clean[field], errors="raise").astype(float)
        except (TypeError, ValueError):
            raise ValueError(f"{field}: expected numeric values or null.") from None
        present = values.dropna()
        if not np.isfinite(present).all() or (present < 0).any():
            raise ValueError(f"{field}: values must be finite and non-negative.")
        if field in POSITIVE and (present <= 0).any():
            raise ValueError(f"{field}: values must be positive.")
        if field in BINARY and not present.isin([0, 1]).all():
            raise ValueError(f"{field}: values must be 0 or 1.")
        if field != "metrekare" and not (present % 1 == 0).all():
            raise ValueError(f"{field}: values must be integers.")
        clean[field] = values
    if (clean["kat_numarasi"] > clean["toplam_kat"]).any():
        raise ValueError("kat_numarasi cannot exceed toplam_kat.")
    for field in CATEGORICAL:
        values = clean[field]
        if not values.dropna().map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError(f"{field}: expected non-empty text or null.")
        clean[field] = values.map(lambda v: v.strip() if isinstance(v, str) else np.nan).astype(object)
    rooms = clean["oda"].dropna()
    if not rooms.empty and not rooms.str.fullmatch(r"[1-9][0-9]?\+[0-9]{1,2}").all():
        raise ValueError("oda must use a room+living-room format, for example 3+1.")
    return clean


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-local ratios; no target values or global statistics are used."""
    clean = validate_features(frame)
    parts = clean["oda"].str.extract(r"^([0-9]+)\+([0-9]+)$").astype(float)
    room_count = parts.sum(axis=1, min_count=2)
    clean["oda_basina_m2"] = clean["metrekare"] / room_count
    clean["kat_orani"] = clean["kat_numarasi"] / clean["toplam_kat"]
    return clean


def load_dataset(path: Path):
    """Reject invalid targets/schemas and duplicate raw features; retain all valid prices."""
    raw = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    if raw.columns.has_duplicates or set(raw.columns) != set(FEATURES + [TARGET]):
        raise ValueError("CSV must contain the 16 expected features and fiyat.")
    features = validate_features(raw.drop(columns=TARGET))
    try:
        target = pd.to_numeric(raw[TARGET], errors="raise").astype(float)
    except (TypeError, ValueError):
        raise ValueError("fiyat must be numeric.") from None
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("All target prices must be finite and strictly positive.")
    if features.duplicated().any():
        raise ValueError("Identical feature rows detected; review duplicates before splitting.")
    if len(raw) < 30:
        raise ValueError("At least 30 records are required for a five-fold evaluation.")
    return features, target


def build_pipeline(estimator, *, drop=None):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC + DERIVED),
        ("categorical", categorical, CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", preprocess),
        ("regressor", estimator),
    ])
    # The estimator learns on log prices; predict() returns original TL values.
    return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)


def build_models(seed=SEED):
    return {
        "median_baseline": DummyRegressor(strategy="median"),
        "log_linear": build_pipeline(LinearRegression(), drop="first"),
        "log_ridge": build_pipeline(Ridge(alpha=1.0)),
        "log_random_forest": build_pipeline(
            RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_depth=12,
                                  random_state=seed, n_jobs=1)
        ),
    }


def metrics(y_true, y_pred):
    """All errors and R-squared are calculated on actual prices, not log prices."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if (not np.isfinite(actual).all() or not np.isfinite(predicted).all()
            or (actual <= 0).any() or (predicted <= 0).any()):
        raise ValueError("Evaluation requires finite, strictly positive prices.")
    return {
        "mae_tl": float(mean_absolute_error(actual, predicted)),
        "rmse_tl": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "mape_percent": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
    }


def evaluate(features, target, *, seed=SEED):
    """Select by training-only CV MAE; evaluate selected model once on holdout."""
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=seed
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    candidates = build_models(seed)
    cv_results = {}
    for name, model in candidates.items():
        scores = cross_validate(model, X_train, y_train, cv=folds, scoring=scoring,
                                error_score="raise", n_jobs=1)
        mae = -scores["test_mae"]
        cv_results[name] = {
            "mean_mae_tl": float(mae.mean()),
            "std_mae_tl": float(mae.std()),
            "mean_rmse_tl": float(-scores["test_rmse"].mean()),
            "mean_r2": float(scores["test_r2"].mean()),
        }
    # Ties resolve by dictionary order, defined in build_models.
    selected = min(cv_results, key=lambda name: cv_results[name]["mean_mae_tl"])
    model = candidates[selected].fit(X_train, y_train)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    prediction = model.predict(X_test)
    baseline_prediction = baseline.predict(X_test)
    report = {
        "split": {"seed": seed, "train_rows": len(X_train), "test_rows": len(X_test),
                  "cv_folds": 5, "selection_metric": "training_cv_mean_mae_tl"},
        "training_cv": cv_results,
        "selected_model": selected,
        "holdout": {"selected": metrics(y_test, prediction), "median_baseline": metrics(y_test, baseline_prediction)},
    }
    predictions = pd.DataFrame({
        "row_index": X_test.index.to_numpy(),
        "actual_tl": y_test.to_numpy(),
        "prediction_tl": prediction,
        "baseline_tl": baseline_prediction,
        "absolute_error_tl": np.abs(y_test.to_numpy() - prediction),
    }).sort_values("row_index")
    return model, report, predictions


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__}


def train(path: Path):
    X, y = load_dataset(path)
    model, report, predictions = evaluate(X, y)
    report["dataset"] = {
        "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(X), "features": len(FEATURES),
    }
    report["versions"] = versions()
    bundle = {"schema_version": MODEL_SCHEMA_VERSION, "model_name": report["selected_model"],
              "versions": report["versions"], "model": model}
    return bundle, report, predictions


def predict(bundle, raw):
    if not isinstance(bundle, dict) or bundle.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("Unsupported local model artifact.")
    if bundle.get("versions", {}).get("scikit_learn") != sklearn.__version__:
        raise ValueError("Use the same scikit-learn version as training.")
    if not isinstance(raw, dict):
        raise ValueError("Property JSON must be an object.")
    frame = validate_features(pd.DataFrame([raw]))
    price = float(bundle["model"].predict(frame)[0])
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Model returned an invalid price.")
    return price
