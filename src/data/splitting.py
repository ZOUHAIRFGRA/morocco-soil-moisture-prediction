from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass
class SplitResult:
    train_idx: np.ndarray
    test_idx: np.ndarray
    name: str


def temporal_split(df: pd.DataFrame, test_years: list[int]) -> SplitResult:
    years = df["date"].dt.year
    test_mask = years.isin(test_years)
    return SplitResult(
        train_idx=df.index[~test_mask].to_numpy(),
        test_idx=df.index[test_mask].to_numpy(),
        name=f"temporal_{'_'.join(map(str, test_years))}",
    )


def spatial_split(df: pd.DataFrame, n_clusters: int, test_cluster: int) -> SplitResult:
    coords = df[["lat", "lon"]].drop_duplicates()
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    coords["cluster"] = kmeans.fit_predict(coords[["lat", "lon"]])
    df = df.merge(coords, on=["lat", "lon"], how="left")
    test_mask = df["cluster"] == test_cluster
    return SplitResult(
        train_idx=df.index[~test_mask].to_numpy(),
        test_idx=df.index[test_mask].to_numpy(),
        name=f"spatial_cluster_{test_cluster}",
    )


def build_default_splits(df: pd.DataFrame) -> list[SplitResult]:
    years = sorted(df["date"].dt.year.unique())
    if len(years) < 3:
        test_years = years[-1:]
    else:
        test_years = years[-2:]

    splits = [temporal_split(df, test_years)]

    n_clusters = min(5, len(df[["lat", "lon"]].drop_duplicates()))
    if n_clusters >= 2:
        splits.append(spatial_split(df, n_clusters=n_clusters, test_cluster=0))

    return splits
