"""Unit and integration tests for data, training, evaluation and inference."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from guess_the_price_home import main
from house_price_model import (
    FEATURES, MODEL_SCHEMA_VERSION, TARGET, build_models, engineer_features,
    evaluate, load_dataset, metrics, predict, validate_features, versions,
)

ROOT = Path(__file__).resolve().parent


class HousingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = load_dataset(ROOT / "ev_fiyatlari.csv")
        cls.sample = json.loads((ROOT / "example_property.json").read_text())

    def frame(self, **changes):
        return pd.DataFrame([{**self.sample, **changes}])

    def test_full_dataset_preserved(self):
        self.assertEqual((1000, 16), self.features.shape)
        self.assertEqual(81422000, self.target.max())
        self.assertEqual(1560000, self.target.min())
        self.assertFalse(self.features.duplicated().any())

    def test_missing_feature_rejected(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            validate_features(self.frame().drop(columns="oda"))

    def test_target_not_allowed_as_feature(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            validate_features(self.frame(fiyat=100))

    def test_invalid_numeric(self):
        for changes in ({"metrekare": 0}, {"metrekare": "bad"}, {"bina_yasi": -1},
                        {"asansor": 2}, {"toplam_kat": 4.5}, {"metrekare": np.inf}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    validate_features(self.frame(**changes))

    def test_inconsistent_floors(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            validate_features(self.frame(kat_numarasi=9))

    def test_invalid_categories(self):
        for changes in ({"oda": "studio"}, {"semt": 7}, {"tip": ""}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    validate_features(self.frame(**changes))

    def test_room_and_floor_ratios(self):
        derived = engineer_features(self.frame())
        self.assertEqual(30, derived["oda_basina_m2"].iloc[0])
        self.assertEqual(0.5, derived["kat_orani"].iloc[0])

    def test_missing_values_do_not_break_feature_engineering(self):
        result = engineer_features(pd.DataFrame([{k: None for k in FEATURES}]))
        self.assertTrue(result.isna().all().all())

    def test_duplicate_rows_and_invalid_targets(self):
        raw = pd.read_csv(ROOT / "ev_fiyatlari.csv", sep=";").head(40)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            pd.concat([raw, raw.iloc[[0]]], ignore_index=True).to_csv(path, sep=";", index=False)
            with self.assertRaisesRegex(ValueError, "Identical"):
                load_dataset(path)
            raw.loc[0, TARGET] = 0
            raw.to_csv(path, sep=";", index=False)
            with self.assertRaisesRegex(ValueError, "strictly positive"):
                load_dataset(path)

    def test_pipeline_learns_only_training_statistics(self):
        training = self.features.iloc[:50].copy()
        model = build_models()["log_ridge"].fit(training, self.target.iloc[:50])
        preprocess = model.regressor_["preprocess"]
        self.assertEqual(training["metrekare"].median(),
                         preprocess.named_transformers_["numeric"]["imputer"].statistics_[0])
        encoder = preprocess.named_transformers_["categorical"]["encoder"]
        self.assertNotIn("unseen_district", encoder.categories_[0])
        result = model.predict(self.frame(semt="unseen_district", metrekare=None))
        self.assertTrue(np.isfinite(result).all() and (result > 0).all())
        self.assertNotIn("unseen_district", encoder.categories_[0])
        missing = model.predict(pd.DataFrame([{k: None for k in FEATURES}]))
        self.assertTrue(np.isfinite(missing).all() and (missing > 0).all())

    def test_metrics_in_original_currency(self):
        result = metrics([100, 200], [80, 200])
        self.assertAlmostEqual(10, result["mae_tl"])
        self.assertAlmostEqual(np.sqrt(200), result["rmse_tl"])
        self.assertAlmostEqual(10, result["mape_percent"])
        self.assertAlmostEqual(0.92, result["r2"])

    def test_evaluation_uses_training_cv_and_disjoint_holdout(self):
        _, report, predictions = evaluate(self.features.iloc[:100], self.target.iloc[:100])
        candidate_scores = report["training_cv"]
        self.assertEqual(min(candidate_scores, key=lambda name: candidate_scores[name]["mean_mae_tl"]),
                         report["selected_model"])
        self.assertEqual(80, report["split"]["train_rows"])
        self.assertEqual(20, report["split"]["test_rows"])
        self.assertEqual(20, predictions["row_index"].nunique())
        np.testing.assert_array_equal(
            self.target.loc[predictions["row_index"]].to_numpy(), predictions["actual_tl"])
        self.assertAlmostEqual(report["holdout"]["selected"]["mae_tl"],
                               predictions["absolute_error_tl"].mean())

    def test_version_and_schema_checks(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            predict({}, self.sample)
        with self.assertRaisesRegex(ValueError, "same scikit-learn"):
            predict({"schema_version": MODEL_SCHEMA_VERSION,
                     "versions": {"scikit_learn": "0.0.0"}}, self.sample)

    def test_trusted_prediction_bundle(self):
        model = build_models()["log_ridge"].fit(self.features.iloc[:50], self.target.iloc[:50])
        bundle = {"schema_version": MODEL_SCHEMA_VERSION, "versions": versions(), "model": model}
        self.assertGreater(predict(bundle, self.sample), 0)
        with self.assertRaisesRegex(ValueError, "JSON must be an object"):
            predict(bundle, [self.sample])

    def test_cli_refuses_untrusted_deserialization(self):
        with patch("guess_the_price_home.joblib.load") as load:
            result = main(["predict", "--model", "anything.joblib", "--input", "anything.json"])
        self.assertEqual(1, result)
        load.assert_not_called()

    def test_cli_does_not_overwrite_artifacts(self):
        with tempfile.TemporaryDirectory() as temp, patch("guess_the_price_home.train") as train:
            self.assertEqual(1, main(["train", "--output-dir", temp]))
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
