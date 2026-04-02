# Morocco Soil Moisture + Irrigation Demand Forecasting (Spatiotemporal)

This project builds a **production-first, script-based pipeline** for Morocco-wide soil moisture prediction and short-term irrigation demand forecasting using multi-source satellite data + hybrid ML/DL.

## What this repo does
- Authenticate and pull data from **Google Earth Engine (GEE)**
- Build a Morocco grid and export multi-source features over time
- Engineer lagged/rolling features and spatial neighbor features
- Train **XGBoost** and **LSTM** baselines with leakage-safe splits
- Evaluate with RMSE/MAE/R2/KGE and export prediction tables

## Quick start
1) Create and activate a Python environment
2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Authenticate GEE (opens a browser, you must login once):

```bash
python -m src.cli auth-gee
```

4) Download data (Morocco-wide weekly features + SMAP soil moisture target):

```bash
python -m src.cli download --start 2018-01-01 --end 2026-03-31
```

5) Build features:

```bash
python -m src.cli build-features
```

6) Train baseline model:

```bash
python -m src.cli train-xgb
```

7) Train LSTM model:

```bash
python -m src.cli train-lstm
```

**GPU handoff point:** If you only have a CPU, stop here and switch to Colab/other GPU before running the LSTM step above. See the GPU section below.

8) Evaluate and generate predictions:

```bash
python -m src.cli evaluate --model xgb
python -m src.cli evaluate --model lstm
python -m src.cli predict --model xgb
```

## Notes on data
- This pipeline uses **GEE collections**: CHIRPS, MODIS NDVI/LST, ERA5-Land, SMAP, SRTM, MCD12Q1 land cover.
- The download step exports a CSV from GEE. Large time ranges can take time; start with 1-2 years.
- If GEE authentication is blocked in your environment, tell me and I will provide a manual data download path.

## GPU step (LSTM)
You can do everything on CPU **until** you reach:

```bash
python -m src.cli train-lstm
```

If you need GPU, use Colab (with the VS Code extension) and follow this order:
1) Push this repo to a GitHub repo (or zip and upload to Colab).
2) In Colab, enable GPU (Runtime -> Change runtime type -> GPU).
3) Install deps: `pip install -r requirements.txt`.
4) Run the LSTM training command above.
5) Download `models/lstm_model.pt` and `models/lstm_norm_stats.npy` back to your local machine.
6) Resume locally for evaluation/prediction:

```bash
python -m src.cli evaluate --model lstm
python -m src.cli predict --model lstm
```

## Folder structure
```
src/
  cli.py
  config.py
  data/
  features/
  models/
  eval/
  predict/

data/raw/            # GEE exports (CSV)
data/processed/      # Feature tables
models/              # Saved model artifacts
outputs/             # Metrics and predictions
```

## Next steps
- Add basin-level focus (Doukkala, Tadla, Haouz)
- Add ConvLSTM/Transformer if you want full grid modeling
- Add uncertainty estimation (quantile loss or MC dropout)
