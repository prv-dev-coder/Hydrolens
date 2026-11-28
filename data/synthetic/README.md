# HydroLens synthetic demonstration data

Everything generated under this directory is fictional demonstration data. It
contains no measured monitoring-station observations, original project rows, or
held-out values. Groundwater values are an arbitrary synthetic index, not depth
measurements, and the scenario is not scientifically calibrated.

From the project root, generate raw synthetic inputs, derive the approved
10-feature schema, fit the existing StandardScaler + Ridge(alpha=10) estimator,
and forecast feature-only operational rows:

```powershell
.\.venv\Scripts\python.exe scripts\synthetic\run_synthetic_pipeline.py
```

The default seed is `20261128`. The generator writes fictional station
coordinates, elevation values, rainfall-grid values, lineament geometry, and
monthly groundwater-index values. The model-ready outputs are kept separate:

- `model_ready/train.csv` and `model_ready/validation.csv` include next-month
  targets, used only for synthetic training and validation.
- `model_ready/operational_features.csv` has no target column and ends at the
  forecast origin month.
- `model_ready/station_forecasts.csv` contains the operational station
  predictions generated from those features.
- `manifest.json` records the seed, split periods, row counts, and synthetic
  provenance.

To load the forecasts, run `run_synthetic_pipeline.py --load-mysql`. This
creates or uses only `hydrolens_synthetic_demo_20261128`. The loader refuses to
write to an existing database without its matching synthetic provenance marker.
It never targets the configured/default HydroLens database. MySQL credentials
are read privately from the environment or root `.env`; they are not printed.

To serve and view this database, set the database name for the API process and
the synthetic display mode for the frontend:

```powershell
$env:MYSQL_DATABASE = "hydrolens_synthetic_demo_20261128"
$env:HYDROLENS_DATA_MODE = "synthetic"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn hydrolens.api:app --host 127.0.0.1 --port 8001
```

In another terminal:

```powershell
Set-Location frontend
$env:VITE_API_BASE_URL = "http://127.0.0.1:8001"
$env:VITE_DATA_MODE = "synthetic" # Optional explicit override; API units also identify demo mode.
npm run dev -- --port 5174
```

The dashboard then displays a persistent synthetic-data warning and labels
results as arbitrary synthetic index units. The API uses the existing `units`
response field to identify synthetic mode; the response shape is unchanged.
Reliability tiers remain heuristic indicators, not calibrated probabilities.
