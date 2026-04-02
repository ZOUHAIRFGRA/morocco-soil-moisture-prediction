from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import LSTM, PATHS
from src.data.splitting import build_default_splits
from src.eval.metrics import kge, mae, r2, rmse
from src.models.lstm_model import SoilMoistureLSTM
from src.models.train_utils import build_feature_matrix, build_lstm_sequences, apply_normalization


def _load_lstm_stats() -> dict[str, tuple[float, float]]:
    stats_path = PATHS.models / "lstm_norm_stats.npy"
    return np.load(stats_path, allow_pickle=True).item()


def _evaluate_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "kge": kge(y_true, y_pred),
    }


def _save_metrics(metrics: dict[str, float], name: str) -> Path:
    out_path = PATHS.outputs / f"metrics_{name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(metrics).to_json(out_path)
    return out_path


def evaluate_model(model_kind: str) -> Path:
    data_path = PATHS.data_processed / "features.csv"
    df = pd.read_csv(data_path, parse_dates=["date"])
    splits = build_default_splits(df)
    split = splits[0]

    if model_kind == "xgb":
        model_path = PATHS.models / "xgb_model.joblib"
        model = joblib.load(model_path)
        X, y = build_feature_matrix(df)
        preds = model.predict(X.iloc[split.test_idx])
        metrics = _evaluate_arrays(y.iloc[split.test_idx].values, preds)
        return _save_metrics(metrics, f"xgb_{split.name}")

    if model_kind == "lstm":
        stats = _load_lstm_stats()
        drop_cols = {"soil_moisture", "date", "point_id", "geometry", ".geo", "gee_index"}
        feature_cols = [c for c in df.columns if c not in drop_cols]
        df[feature_cols] = apply_normalization(df[feature_cols], stats)
        Xn, y = build_lstm_sequences(df, lookback=LSTM.lookback)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SoilMoistureLSTM(
            num_features=X.shape[-1],
            hidden_size=LSTM.hidden_size,
            num_layers=LSTM.num_layers,
            dropout=LSTM.dropout,
        ).to(device)
        model.load_state_dict(torch.load(PATHS.models / "lstm_model.pt", map_location=device))
        model.eval()

        with torch.no_grad():
            preds = model(torch.tensor(Xn, dtype=torch.float32).to(device)).cpu().numpy()

        metrics = _evaluate_arrays(y, preds)
        return _save_metrics(metrics, f"lstm_{split.name}")

    raise ValueError("Unknown model type")
