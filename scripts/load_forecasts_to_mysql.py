"""Load prepared validation_2023 Ridge(alpha=10) station forecasts into MySQL.

Safeguards:
- Fits Ridge(alpha=10.0) strictly on `train_2016_2022`.
- Generates forecasts ONLY for `validation_2023`.
- Drops `test_2024` immediately on load and never accesses or stores it.
- Uses environment variables from `.env` via `ForecastRepository.from_env()`.

Usage:
    python scripts/load_forecasts_to_mysql.py
"""

from pathlib import Path
import sys

# Ensure `src` is importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from hydrolens.db import ForecastRepository
from hydrolens.spatial_estimator import fit_ridge_forecaster, generate_station_forecasts


DATA_PATH = Path("data/preprocessed/11_model_ready_train_validation_test.csv")


def main() -> None:
    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found at {DATA_PATH.resolve()}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH, dtype={"station_code": str})
    # Immediately exclude test_2024
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()

    model = fit_ridge_forecaster(train_df)
    station_forecasts = generate_station_forecasts(model, val_df)

    repo = ForecastRepository.from_env()
    repo.ensure_schema()
    count = repo.upsert_station_forecasts(station_forecasts, model_name="ridge_alpha_10")
    print(f"Loaded {count:,} validation_2023 station-month forecasts into MySQL.")


if __name__ == "__main__":
    main()
