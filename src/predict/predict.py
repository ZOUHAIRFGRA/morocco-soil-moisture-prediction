from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import LSTM, PATHS
from src.models.lstm_model import SoilMoistureLSTM
from src.models.train_utils import build_feature_matrix, build_lstm_sequences, apply_normalization


def run_predictions(model_kind: str) -> Path:
    data_path = PATHS.data_processed / "features.csv"
    df = pd.read_csv(data_path, parse_dates=["date"])

    if model_kind == "xgb":
        model = joblib.load(PATHS.models / "xgb_model.joblib")
        X, _ = build_feature_matrix(df)
        preds = model.predict(X)
        out_df = df[["point_id", "lat", "lon", "date"]].copy()
        out_df["soil_moisture_pred"] = preds
    else:
        stats = np.load(PATHS.models / "lstm_norm_stats.npy", allow_pickle=True).item()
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

        out_df = pd.DataFrame({"soil_moisture_pred": preds, "soil_moisture_true": y})

    out_path = PATHS.outputs / f"predictions_{model_kind}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_path
