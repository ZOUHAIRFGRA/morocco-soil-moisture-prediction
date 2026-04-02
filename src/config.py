from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_interim: Path = PROJECT_ROOT / "data" / "interim"
    models: Path = PROJECT_ROOT / "models"
    outputs: Path = PROJECT_ROOT / "outputs"
    cache: Path = PROJECT_ROOT / ".cache"


@dataclass(frozen=True)
class DataConfig:
    start_date: str = "2018-01-01"
    end_date: str = "2023-12-31"
    freq_days: int = 7
    grid_spacing_km: float = 10.0
    scale_meters: int = 10000
    target_band: str = "ssm"


@dataclass(frozen=True)
class FeatureConfig:
    lags: tuple[int, ...] = (1, 2, 4)
    rolling_windows: tuple[int, ...] = (2, 4, 8)
    neighbor_k: int = 8


@dataclass(frozen=True)
class XGBConfig:
    n_estimators: int = 600
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 8
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 256
    epochs: int = 20
    lr: float = 1e-3


PATHS = ProjectPaths()
DATA = DataConfig()
FEATURES = FeatureConfig()
XGB = XGBConfig()
LSTM = LSTMConfig()


def ensure_dirs() -> None:
    for path in (
        PATHS.data_raw,
        PATHS.data_processed,
        PATHS.data_interim,
        PATHS.models,
        PATHS.outputs,
        PATHS.cache,
    ):
        path.mkdir(parents=True, exist_ok=True)
