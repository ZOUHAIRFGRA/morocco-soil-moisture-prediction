from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from src.config import FEATURES, PATHS


def _load_raw_tables(raw_dir: Path) -> pd.DataFrame:
    csvs = sorted(raw_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError("No CSV files found in data/raw")

    frames = []
    for csv_path in csvs:
        df = pd.read_csv(csv_path)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    return data


def _parse_geo(geo_val: object) -> tuple[float | None, float | None]:
    if geo_val is None or (isinstance(geo_val, float) and np.isnan(geo_val)):
        return None, None
    try:
        if isinstance(geo_val, str):
            geo_val = json.loads(geo_val)
        coords = geo_val.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            return float(coords[1]), float(coords[0])
    except Exception:
        return None, None
    return None, None


def _prepare_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.rename(columns={"system:index": "gee_index"})
    df["date"] = pd.to_datetime(df["date"])

    if "lat" not in df.columns or "lon" not in df.columns:
        if ".geo" in df.columns:
            coords = df[".geo"].apply(_parse_geo)
            df["lat"] = coords.apply(lambda t: t[0])
            df["lon"] = coords.apply(lambda t: t[1])
        elif "geometry" in df.columns:
            coords = df["geometry"].apply(_parse_geo)
            df["lat"] = coords.apply(lambda t: t[0])
            df["lon"] = coords.apply(lambda t: t[1])

    if "point_id" not in df.columns:
        df["point_id"] = df.apply(lambda r: f"p_{r['lat']}_{r['lon']}", axis=1)

    df = df.dropna(subset=["soil_moisture", "lat", "lon"])
    return df


def _compute_lags(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.sort_values(["point_id", "date"]).copy()
    for lag in FEATURES.lags:
        for col in columns:
            df[f"{col}_lag{lag}"] = df.groupby("point_id")[col].shift(lag)
    return df


def _compute_rollings(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.sort_values(["point_id", "date"]).copy()
    for window in FEATURES.rolling_windows:
        for col in columns:
            df[f"{col}_roll{window}"] = (
                df.groupby("point_id")[col].rolling(window).mean().reset_index(level=0, drop=True)
            )
    return df


def _compute_spi(df: pd.DataFrame, precip_col: str = "precip_7d") -> pd.Series:
    roll = df.groupby("point_id")[precip_col].rolling(8).mean().reset_index(level=0, drop=True)
    mean = roll.groupby(df["point_id"]).transform("mean")
    std = roll.groupby(df["point_id"]).transform("std").replace(0, np.nan)
    spi = (roll - mean) / std
    return spi


def _neighbor_features(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    coords = df[["lat", "lon", "point_id"]].drop_duplicates().reset_index(drop=True)
    coords["idx"] = np.arange(len(coords))
    tree = KDTree(coords[["lat", "lon"]].values)
    df = df.merge(coords, on=["lat", "lon", "point_id"], how="left")

    for date, group in df.groupby("date"):
        indices = group["idx"].values
        _, neighbors = tree.query(coords.loc[indices, ["lat", "lon"]].values, k=FEATURES.neighbor_k)
        for col in value_cols:
            neighbor_vals = group.set_index("idx")[col].reindex(neighbors.flatten()).values
            neighbor_vals = neighbor_vals.reshape(neighbors.shape)
            df.loc[group.index, f"{col}_nbr_mean"] = np.nanmean(neighbor_vals, axis=1)
    return df


def build_feature_table() -> Path:
    raw_df = _load_raw_tables(PATHS.data_raw)
    df = _prepare_table(raw_df)

    base_cols = [
        "ndvi",
        "lst_c",
        "precip_7d",
        "t2m_c",
        "evap_m",
        "ssrd_jm2",
        "elevation_m",
        "slope_deg",
        "landcover",
    ]
    base_cols = [c for c in base_cols if c in df.columns]

    df = _compute_lags(df, base_cols)
    df = _compute_rollings(df, base_cols)
    df["spi_8w"] = _compute_spi(df)
    df = _neighbor_features(df, ["soil_moisture", "ndvi", "precip_7d"])

    df = df.dropna().reset_index(drop=True)

    out_path = PATHS.data_processed / "features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path
