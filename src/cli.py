from __future__ import annotations

import argparse

from src.config import DATA, LSTM, PATHS, XGB, ensure_dirs
from src.data.gee_download import download_gee_timeseries
from src.features.feature_engineering import build_feature_table
from src.models.lstm_model import train_lstm_model
from src.models.xgb_model import train_xgb_model
from src.eval.evaluate import evaluate_model
from src.predict.predict import run_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Morocco soil moisture forecasting")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("auth-gee", help="Authenticate Google Earth Engine")

    download_parser = subparsers.add_parser("download", help="Download GEE data")
    download_parser.add_argument("--start", default=DATA.start_date)
    download_parser.add_argument("--end", default=DATA.end_date)
    download_parser.add_argument(
        "--local",
        action="store_true",
        help="Export CSVs locally instead of Drive",
    )

    subparsers.add_parser("build-features", help="Build feature table")

    subparsers.add_parser("train-xgb", help="Train XGBoost baseline")

    subparsers.add_parser("train-lstm", help="Train LSTM baseline")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model")
    eval_parser.add_argument("--model", choices=["xgb", "lstm"], required=True)

    pred_parser = subparsers.add_parser("predict", help="Generate predictions")
    pred_parser.add_argument("--model", choices=["xgb", "lstm"], required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    if args.command == "auth-gee":
        from src.data.gee_download import authenticate_gee

        authenticate_gee()
        return

    if args.command == "download":
        download_gee_timeseries(start_date=args.start, end_date=args.end, export_local=args.local)
        return

    if args.command == "build-features":
        build_feature_table()
        return

    if args.command == "train-xgb":
        train_xgb_model(config=XGB)
        return

    if args.command == "train-lstm":
        train_lstm_model(config=LSTM)
        return

    if args.command == "evaluate":
        evaluate_model(model_kind=args.model)
        return

    if args.command == "predict":
        run_predictions(model_kind=args.model)
        return


if __name__ == "__main__":
    main()
