"""Command-line training and inference for the house-price experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

from house_price_model import predict, train


def parser():
    cli = argparse.ArgumentParser(description="Reproducible housing regression experiment (not a valuation service).")
    commands = cli.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train, evaluate and save local artifacts.")
    training.add_argument("--data", type=Path, default=Path(__file__).with_name("ev_fiyatlari.csv"))
    training.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    inference = commands.add_parser("predict", help="Predict from a JSON feature object.")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--trust-local-model", action="store_true",
                           help="Confirm that this joblib artifact was created by your own trusted training run.")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "train":
            if args.output_dir.exists():
                raise ValueError("Output directory already exists; choose a new directory.")
            bundle, report, predictions = train(args.data)
            args.output_dir.mkdir(parents=True, exist_ok=False)
            joblib.dump(bundle, args.output_dir / "model.joblib")
            (args.output_dir / "metrics.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            predictions.to_csv(args.output_dir / "predictions.csv", index=False)
            print(json.dumps(report, indent=2, allow_nan=False))
            print(f"Artifacts saved to {args.output_dir}")
        else:
            if not args.trust_local_model:
                raise ValueError("Only load a trusted local artifact; --trust-local-model is required.")
            raw = json.loads(args.input.read_text(encoding="utf-8"))
            bundle = joblib.load(args.model)
            price = predict(bundle, raw)
            print(json.dumps({"predicted_price_tl": round(price, 2),
                              "model": bundle["model_name"],
                              "notice": "Dataset experiment; not a property appraisal."}, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
