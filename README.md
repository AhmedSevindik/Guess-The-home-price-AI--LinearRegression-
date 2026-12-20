# House Price Prediction — Linear Regression

[![Python CI](https://github.com/AhmedSevindik/Guess-The-home-price-AI--LinearRegression-/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedSevindik/Guess-The-home-price-AI--LinearRegression-/actions/workflows/ci.yml)

A reproducible Python regression experiment for estimating housing prices using the bundled 1,000-row Istanbul district dataset. Compares a median baseline, log-linear regression, Ridge regression and a random forest. **For educational use only; not a real-world property valuation service.**

## Evaluation

The reference run uses all 1,000 valid records, an 80/20 split (seed 42) and five-fold cross-validation **only on the 800 training records**. Candidate selection uses mean CV MAE in Turkish lira (TL). Preprocessing is fitted inside each training fold. The held-out 200 records are used to evaluate the selected model and baseline without selecting on test results.

| Candidate | Training CV MAE (TL) | Mean CV RMSE (TL) |
|---|---:|---:|
| Median baseline | 6,021,914 | 9,525,970 |
| **Log-linear regression (selected)** | **692,603** | **1,084,870** |
| Log-Ridge regression | 778,836 | 1,323,837 |
| Log-random forest | 2,267,619 | 4,176,626 |

| Holdout metric (original TL scale) | Selected model | Median baseline |
|---|---:|---:|
| MAE | 587,588 TL | 5,066,880 TL |
| RMSE | 878,441 TL | 7,636,616 TL |
| R² | 0.9859 | -0.0643 |
| MAPE | 5.77% | 60.70% |

See [evaluation.json](evaluation.json) for the exact reference run, seed, dataset hash and software versions. These are **internal, dataset-specific** scores, not evidence of market accuracy. Previous results measured R² on log prices and filtered the dataset before splitting; they are not directly comparable.

## Quick start

Requires Python 3.12.

```bash
git clone https://github.com/AhmedSevindik/Guess-The-home-price-AI--LinearRegression-.git
cd Guess-The-home-price-AI--LinearRegression-
python -m venv .venv
```

Activate the environment: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\Activate.ps1` (Windows PowerShell).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python guess_the_price_home.py train --output-dir artifacts
python guess_the_price_home.py predict --model artifacts/model.joblib --input example_property.json --trust-local-model
```

Use a new output directory for each training run. Training produces:

- `model.joblib`: fitted model and schema/version metadata.
- `metrics.json`: CV, holdout, dataset fingerprint and runtime versions.
- `predictions.csv`: actual and predicted prices, baseline and absolute errors for the holdout rows.

Generated artifacts are ignored by Git. **Only load a joblib file from your own trusted training run; deserializing untrusted files can execute code.** Use the same dependency versions for inference.

## Data and methodology

- Target: `fiyat` (TL). Features: floor area, district, property type, room layout, ownership, duplex status, age, floor, total floors, bathrooms, balconies, parking, elevator, heating, orientation and view.
- The CSV is semicolon-delimited. All 1,000 existing records are preserved; non-positive targets, impossible values, incorrect schemas or duplicate feature rows are rejected.
- Room area and relative floor are computed per property. Numeric fields use median imputation and scaling; categorical fields use a missing sentinel and one-hot encoding (unseen categories are handled).
- Regression models learn log prices and predict in TL. The baseline predicts the median training price.
- [example_property.json](example_property.json) shows the required input fields. Missing values can be represented by JSON null, but each field must be present.
- The reference model is fitted on the training partition, not the full dataset, so the saved artifact corresponds to the holdout evaluation.

## Limitations

The dataset's original source, collection date and sampling process were not documented in the existing repository. It is not verified as real transaction data. A random split cannot validate performance over time, on unseen neighborhoods or on an independent market dataset. A high R² on this dataset does not establish generalization to actual homes. Missing or unseen feature values can further reduce reliability.

## Project structure

| File | Purpose |
|---|---|
| `house_price_model.py` | Validation, features, pipelines, CV, holdout and inference |
| `guess_the_price_home.py` | CLI for training and predictions |
| `test_house_price_model.py` | Automated regression and integration tests |
| `ev_fiyatlari.csv` | Original bundled dataset |
| `requirements.txt` | Version-pinned Python dependencies |
| `evaluation.json` | Reproducible reference evaluation |
| `.github/workflows/ci.yml` | Automated tests and end-to-end smoke run |

## Türkçe özet

İstanbul'daki 10 semti içeren mevcut 1.000 kayıtla hazırlanan, eğitim amaçlı ev fiyatı tahmini deneyi. Modeller yalnız eğitim bölümündeki çapraz doğrulama skorlarıyla seçilir; ayrı 200 kayıt üzerinde TL bazlı MAE, RMSE, R² ve MAPE raporlanır. Veri kaynağı bağımsız doğrulanmadığından sonuçlar gerçek emlak değerlemesi için kullanılmamalıdır.
