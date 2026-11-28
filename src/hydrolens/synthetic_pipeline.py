"""Deterministic synthetic inputs and model-ready features for demo-only runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .spatial_estimator import (
    APPROVED_FEATURES,
    TARGET_COL,
    fit_ridge_forecaster,
    generate_station_forecasts,
)


SYNTHETIC_SEED = 20261128
SYNTHETIC_START_MONTH = "2015-01"
TRAIN_START_MONTH = "2016-01"
TRAIN_END_MONTH = "2022-11"
VALIDATION_START_MONTH = "2022-12"
VALIDATION_END_MONTH = "2023-11"
OPERATIONAL_START_MONTH = "2024-01"
OPERATIONAL_END_MONTH = "2026-11"

RAW_FILE_NAMES = {
    "stations": "stations.csv",
    "lineaments": "lineaments.csv",
    "daily_rainfall": "daily_rainfall.csv",
    "monthly_groundwater": "monthly_groundwater.csv",
}

_RAIN_PROBABILITY_BY_MONTH = np.array(
    [0.05, 0.06, 0.08, 0.12, 0.20, 0.32, 0.39, 0.41, 0.43, 0.34, 0.19, 0.08]
)
_DEG_PER_KM_LAT = 1.0 / 111.195


def _local_to_wgs84(
    x_km: float,
    y_km: float,
    center_lat: float,
    center_lon: float,
) -> tuple[float, float]:
    latitude = center_lat + y_km * _DEG_PER_KM_LAT
    longitude = center_lon + x_km * _DEG_PER_KM_LAT / math.cos(math.radians(center_lat))
    return latitude, longitude


def _point_to_segment_distance(
    x: float,
    y: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.hypot(x - x1, y - y1)
    fraction = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length_squared))
    return math.hypot(x - (x1 + fraction * dx), y - (y1 + fraction * dy))


def _nearest_lineament_distance(station: Mapping[str, object], lineaments: pd.DataFrame) -> float:
    x = float(station["local_x_km"])
    y = float(station["local_y_km"])
    return min(
        _point_to_segment_distance(
            x,
            y,
            float(lineament.x1_km),
            float(lineament.y1_km),
            float(lineament.x2_km),
            float(lineament.y2_km),
        )
        for lineament in lineaments.itertuples(index=False)
    )


def generate_synthetic_raw_sources(
    seed: int = SYNTHETIC_SEED,
    station_count: int = 49,
    grid_size: int = 6,
    end_month: str = OPERATIONAL_END_MONTH,
) -> dict[str, pd.DataFrame]:
    """Generate fictional source tables; no project or external data is read."""
    if station_count < 4:
        raise ValueError("station_count must be at least 4 for spatial estimation.")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    try:
        end_period = pd.Period(end_month, freq="M")
    except (TypeError, ValueError) as exc:
        raise ValueError("end_month must use YYYY-MM format.") from exc
    if end_period < pd.Period(VALIDATION_END_MONTH, freq="M") + 1:
        raise ValueError("end_month must include the final synthetic validation target month.")

    layout_rng = np.random.default_rng(seed)
    center_lat = 12.97
    center_lon = 77.59
    station_side = math.ceil(math.sqrt(station_count))
    station_spacing_km = 3.0
    station_locations: list[tuple[float, float]] = []
    for row in range(station_side):
        for column in range(station_side):
            if len(station_locations) >= station_count:
                break
            x = (column - (station_side - 1) / 2) * station_spacing_km
            y = (row - (station_side - 1) / 2) * station_spacing_km
            x += float(layout_rng.uniform(-0.15, 0.15))
            y += float(layout_rng.uniform(-0.15, 0.15))
            station_locations.append((x, y))

    extent_km = max(
        max(abs(x) for x, _ in station_locations),
        max(abs(y) for _, y in station_locations),
    ) + 3.0
    lineament_rows = [
        {
            "line_id": "SYN-L01",
            "x1_km": -extent_km,
            "y1_km": -2.0,
            "x2_km": extent_km,
            "y2_km": 2.0,
        },
        {
            "line_id": "SYN-L02",
            "x1_km": -3.0,
            "y1_km": -extent_km,
            "x2_km": 3.0,
            "y2_km": extent_km,
        },
        {
            "line_id": "SYN-L03",
            "x1_km": -extent_km,
            "y1_km": extent_km * 0.55,
            "x2_km": extent_km,
            "y2_km": -extent_km * 0.55,
        },
    ]
    lineaments = pd.DataFrame(lineament_rows)

    station_rows = []
    for index, (x, y) in enumerate(station_locations, start=1):
        latitude, longitude = _local_to_wgs84(x, y, center_lat, center_lon)
        station_rows.append(
            {
                "station_code": f"SYN-{index:04d}",
                "latitude": latitude,
                "longitude": longitude,
                "local_x_km": x,
                "local_y_km": y,
                "elevation_m": 780.0 + 4.0 * x - 2.5 * y + float(layout_rng.normal(0, 3)),
            }
        )
    stations = pd.DataFrame(station_rows)

    cell_axis = np.linspace(-extent_km, extent_km, grid_size)
    grid_rows = []
    for row, y in enumerate(cell_axis):
        for column, x in enumerate(cell_axis):
            latitude, longitude = _local_to_wgs84(float(x), float(y), center_lat, center_lon)
            grid_rows.append(
                {
                    "grid_id": f"SYN-G{row * grid_size + column + 1:03d}",
                    "latitude": latitude,
                    "longitude": longitude,
                    "local_x_km": float(x),
                    "local_y_km": float(y),
                }
            )
    grid_cells = pd.DataFrame(grid_rows)

    start_date = pd.Period(SYNTHETIC_START_MONTH, freq="M").start_time
    end_date = end_period.end_time.normalize()
    dates = pd.date_range(start_date, end_date, freq="D")
    month_probabilities = _RAIN_PROBABILITY_BY_MONTH[dates.month.to_numpy() - 1]
    rain_rng = np.random.default_rng(seed + 1)
    region_wet_day = rain_rng.random(len(dates)) < month_probabilities * 0.62
    rainfall_parts = []
    for cell in grid_cells.itertuples(index=False):
        local_wet_day = rain_rng.random(len(dates)) < month_probabilities * 0.12
        wet_days = region_wet_day | local_wet_day
        cell_factor = float(rain_rng.uniform(0.85, 1.15))
        amounts = rain_rng.gamma(shape=1.8, scale=10.0, size=len(dates))
        rainfall_parts.append(
            pd.DataFrame(
                {
                    "grid_id": cell.grid_id,
                    "latitude": cell.latitude,
                    "longitude": cell.longitude,
                    "local_x_km": cell.local_x_km,
                    "local_y_km": cell.local_y_km,
                    "date": dates,
                    "rainfall_mm": np.where(wet_days, amounts * cell_factor, 0.0).round(3),
                }
            )
        )
    daily_rainfall = pd.concat(rainfall_parts, ignore_index=True)

    station_grid = []
    for station in stations.itertuples(index=False):
        distances = np.hypot(
            grid_cells["local_x_km"].to_numpy() - station.local_x_km,
            grid_cells["local_y_km"].to_numpy() - station.local_y_km,
        )
        cell = grid_cells.iloc[int(np.argmin(distances))]
        station_grid.append({"station_code": station.station_code, "grid_id": cell["grid_id"]})
    station_grid_df = pd.DataFrame(station_grid)
    daily_for_monthly = daily_rainfall.assign(
        year_month=daily_rainfall["date"].dt.strftime("%Y-%m")
    )
    monthly_grid_rain = (
        daily_for_monthly.groupby(["grid_id", "year_month"], as_index=False)["rainfall_mm"]
        .sum()
        .rename(columns={"rainfall_mm": "rainfall_mm_month"})
    )
    station_monthly_rain = (
        station_grid_df.merge(monthly_grid_rain, on="grid_id", validate="many_to_many")
        .drop(columns="grid_id")
    )

    months = pd.period_range(SYNTHETIC_START_MONTH, end_period, freq="M").astype(str)
    station_rain_lookup = station_monthly_rain.set_index(["station_code", "year_month"])[
        "rainfall_mm_month"
    ]
    state_rng = np.random.default_rng(seed + 2)
    regional_shocks = state_rng.normal(0.0, 0.22, size=len(months))
    regional_state = np.zeros(len(months), dtype=float)
    for month_index in range(1, len(months)):
        regional_state[month_index] = (
            0.72 * regional_state[month_index - 1] + regional_shocks[month_index]
        )

    groundwater_rows = []
    for station in stations.to_dict(orient="records"):
        distance = _nearest_lineament_distance(station, lineaments)
        base_level = (
            24.0
            + 0.035 * float(station["local_x_km"])
            - 0.025 * float(station["local_y_km"])
            + 0.004 * (float(station["elevation_m"]) - 780.0)
            + 0.06 * distance
            + float(state_rng.normal(0.0, 0.4))
        )
        level = base_level + float(state_rng.normal(0.0, 0.45))
        prior_rain = 100.0
        for month_index, year_month in enumerate(months):
            if month_index > 0:
                level = (
                    base_level
                    + 0.84 * (level - base_level)
                    + 0.012 * (prior_rain - 100.0)
                    + regional_state[month_index]
                    + float(state_rng.normal(0.0, 0.18))
                )
            groundwater_rows.append(
                {
                    "station_code": station["station_code"],
                    "year_month": year_month,
                    "groundwater_level_value": round(level, 6),
                }
            )
            prior_rain = float(station_rain_lookup.loc[(station["station_code"], year_month)])

    return {
        "stations": stations,
        "lineaments": lineaments,
        "daily_rainfall": daily_rainfall,
        "monthly_groundwater": pd.DataFrame(groundwater_rows),
    }


def write_synthetic_raw_sources(
    raw_sources: Mapping[str, pd.DataFrame],
    output_dir: Path,
    seed: int = SYNTHETIC_SEED,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in RAW_FILE_NAMES.items():
        if key not in raw_sources:
            raise ValueError(f"Missing synthetic raw source: {key}")
        raw_sources[key].to_csv(output_dir / filename, index=False)
    end_month = raw_sources["daily_rainfall"]["date"].max()
    if not isinstance(end_month, pd.Timestamp):
        end_month = pd.to_datetime(end_month)
    manifest = {
        "dataset_id": "hydrolens-synthetic-demo-v1",
        "provenance": "Entirely synthetic data generated by HydroLens; no measured or held-out data.",
        "seed": seed,
        "generator": "hydrolens.synthetic_pipeline.generate_synthetic_raw_sources",
        "periods": {
            "raw": [SYNTHETIC_START_MONTH, end_month.strftime("%Y-%m")],
            "train_origins": [TRAIN_START_MONTH, TRAIN_END_MONTH],
            "validation_origins": [VALIDATION_START_MONTH, VALIDATION_END_MONTH],
            "operational_origins": [
                OPERATIONAL_START_MONTH,
                min(end_month.strftime("%Y-%m"), OPERATIONAL_END_MONTH),
            ],
        },
        "parameters": {
            "station_count": int(len(raw_sources["stations"])),
            "rainfall_grid_cells": int(raw_sources["daily_rainfall"]["grid_id"].nunique()),
        },
        "scientific_calibration": False,
        "groundwater_value_semantics": "Synthetic arbitrary index; not a measured depth or calibrated unit.",
    }
    (output_dir.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def read_synthetic_raw_sources(raw_dir: Path) -> dict[str, pd.DataFrame]:
    sources = {}
    for key, filename in RAW_FILE_NAMES.items():
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required synthetic source file not found: {path}")
        if key == "daily_rainfall":
            sources[key] = pd.read_csv(path, parse_dates=["date"])
        else:
            sources[key] = pd.read_csv(path)
    return sources


def _validate_source_tables(raw_sources: Mapping[str, pd.DataFrame]) -> None:
    required = {
        "stations": {"station_code", "latitude", "longitude", "local_x_km", "local_y_km", "elevation_m"},
        "lineaments": {"line_id", "x1_km", "y1_km", "x2_km", "y2_km"},
        "daily_rainfall": {"grid_id", "date", "rainfall_mm", "local_x_km", "local_y_km"},
        "monthly_groundwater": {"station_code", "year_month", "groundwater_level_value"},
    }
    for name, columns in required.items():
        if name not in raw_sources:
            raise ValueError(f"Missing synthetic source table: {name}")
        missing = columns - set(raw_sources[name].columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    stations = raw_sources["stations"]
    if stations.empty or stations["station_code"].duplicated().any():
        raise ValueError("Synthetic station IDs must be present and unique.")
    if not stations["station_code"].astype(str).str.startswith("SYN-").all():
        raise ValueError("Synthetic station IDs must be unique and use the SYN- prefix.")
    if raw_sources["lineaments"].empty:
        raise ValueError("At least one synthetic lineament is required.")
    groundwater = raw_sources["monthly_groundwater"]
    if groundwater.duplicated(["station_code", "year_month"]).any():
        raise ValueError("Synthetic groundwater has duplicate station-month records.")
    if not set(groundwater["station_code"]).issubset(set(stations["station_code"])):
        raise ValueError("Synthetic groundwater contains unknown station IDs.")
    if groundwater["groundwater_level_value"].isna().any():
        raise ValueError("Synthetic groundwater values must not be missing.")
    pd.PeriodIndex(groundwater["year_month"], freq="M")
    rainfall = raw_sources["daily_rainfall"]
    if rainfall.duplicated(["grid_id", "date"]).any():
        raise ValueError("Synthetic rainfall has duplicate grid-day records.")
    rain_values = pd.to_numeric(rainfall["rainfall_mm"], errors="coerce")
    if rain_values.isna().any() or not np.isfinite(rain_values.to_numpy()).all() or (rain_values < 0).any():
        raise ValueError("Synthetic rainfall values must be finite and non-negative.")
    station_values = stations[["latitude", "longitude", "local_x_km", "local_y_km", "elevation_m"]]
    if station_values.isna().any().any() or not np.isfinite(station_values.to_numpy(dtype=float)).all():
        raise ValueError("Synthetic station metadata must be finite and complete.")


def _month_offset(year_month: str, offset: int) -> str:
    return str(pd.Period(year_month, freq="M") + offset)


def prepare_synthetic_splits(
    raw_sources: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Build model features and attach targets only to train and validation rows."""
    _validate_source_tables(raw_sources)
    stations = raw_sources["stations"].copy()
    lineaments = raw_sources["lineaments"]
    rainfall = raw_sources["daily_rainfall"].copy()
    groundwater = raw_sources["monthly_groundwater"].copy()

    rainfall["date"] = pd.to_datetime(rainfall["date"], errors="raise")
    rainfall["year_month"] = rainfall["date"].dt.strftime("%Y-%m")
    rainfall_monthly = (
        rainfall.groupby(["grid_id", "year_month"], as_index=False)
        .agg(rainfall_mm_month=("rainfall_mm", "sum"))
    )
    grid_locations = rainfall.drop_duplicates("grid_id")[["grid_id", "local_x_km", "local_y_km"]]
    station_grid_rows = []
    for station in stations.itertuples(index=False):
        distances = np.hypot(
            grid_locations["local_x_km"].to_numpy() - station.local_x_km,
            grid_locations["local_y_km"].to_numpy() - station.local_y_km,
        )
        station_grid_rows.append({
            "station_code": station.station_code,
            "grid_id": grid_locations.iloc[int(np.argmin(distances))]["grid_id"],
        })
    station_grid = pd.DataFrame(station_grid_rows)
    station_rainfall = station_grid.merge(rainfall_monthly, on="grid_id", validate="many_to_many")
    station_rainfall = station_rainfall.drop(columns="grid_id")

    station_metadata = stations[
        [
            "station_code",
            "latitude",
            "longitude",
            "elevation_m",
            "local_x_km",
            "local_y_km",
        ]
    ].copy()
    station_metadata["nearest_lineament_distance_km"] = [
        _nearest_lineament_distance(row, lineaments)
        for row in station_metadata.to_dict(orient="records")
    ]
    features = groundwater.merge(station_metadata, on="station_code", validate="many_to_one")
    features = features.merge(
        station_rainfall,
        on=["station_code", "year_month"],
        validate="one_to_one",
    )
    features = features.sort_values(["station_code", "year_month"]).reset_index(drop=True)
    grouped = features.groupby("station_code", sort=False)
    features["groundwater_lag_1_month_value"] = grouped["groundwater_level_value"].shift(1)
    features["rainfall_lag_1m_mm"] = grouped["rainfall_mm_month"].shift(1)
    features["rainfall_lag_3m_mm"] = grouped["rainfall_mm_month"].shift(3)
    features["rainfall_lag_6m_mm"] = grouped["rainfall_mm_month"].shift(6)
    features["rainfall_3month_sum_mm"] = grouped["rainfall_mm_month"].transform(
        lambda values: values.rolling(3, min_periods=3).sum()
    )
    features["rainfall_6month_sum_mm"] = grouped["rainfall_mm_month"].transform(
        lambda values: values.rolling(6, min_periods=6).sum()
    )

    origin_periods = pd.PeriodIndex(features["year_month"], freq="M")
    train_mask = (origin_periods >= pd.Period(TRAIN_START_MONTH, freq="M")) & (
        origin_periods <= pd.Period(TRAIN_END_MONTH, freq="M")
    )
    validation_mask = (origin_periods >= pd.Period(VALIDATION_START_MONTH, freq="M")) & (
        origin_periods <= pd.Period(VALIDATION_END_MONTH, freq="M")
    )
    operational_mask = (origin_periods >= pd.Period(OPERATIONAL_START_MONTH, freq="M")) & (
        origin_periods <= pd.Period(OPERATIONAL_END_MONTH, freq="M")
    )

    model_columns = ["station_code", "latitude", "longitude", "year_month", *APPROVED_FEATURES]
    train_validation = features.loc[train_mask | validation_mask, model_columns].copy()
    target_months = {
        _month_offset(month, 1)
        for month in (
            pd.period_range(TRAIN_START_MONTH, TRAIN_END_MONTH, freq="M").astype(str).tolist()
            + pd.period_range(
                VALIDATION_START_MONTH,
                VALIDATION_END_MONTH,
                freq="M",
            ).astype(str).tolist()
        )
    }
    future_labels = groundwater.loc[
        groundwater["year_month"].isin(target_months),
        ["station_code", "year_month", "groundwater_level_value"],
    ].copy()
    future_labels["year_month"] = future_labels["year_month"].map(
        lambda month: _month_offset(month, -1)
    )
    future_labels = future_labels.rename(columns={"groundwater_level_value": TARGET_COL})
    train_validation = train_validation.merge(
        future_labels,
        on=["station_code", "year_month"],
        how="left",
        validate="one_to_one",
    )

    output_columns = [*model_columns, TARGET_COL]
    train_periods = pd.PeriodIndex(train_validation["year_month"], freq="M")
    train = train_validation.loc[
        (train_periods >= pd.Period(TRAIN_START_MONTH, freq="M"))
        & (train_periods <= pd.Period(TRAIN_END_MONTH, freq="M")),
        output_columns,
    ].copy()
    validation = train_validation.loc[
        (train_periods >= pd.Period(VALIDATION_START_MONTH, freq="M"))
        & (train_periods <= pd.Period(VALIDATION_END_MONTH, freq="M")),
        output_columns,
    ].copy()
    operational = features.loc[operational_mask, model_columns].copy()

    for name, frame, target_required in (
        ("train", train, True),
        ("validation", validation, True),
        ("operational_features", operational, False),
    ):
        _validate_model_ready_frame(name, frame, target_required)
    if TARGET_COL in operational.columns:
        raise ValueError("Operational synthetic features must not contain future targets.")
    return {"train": train, "validation": validation, "operational_features": operational}


def _validate_model_ready_frame(name: str, frame: pd.DataFrame, target_required: bool) -> None:
    required = {"station_code", "latitude", "longitude", "year_month", *APPROVED_FEATURES}
    if target_required:
        required.add(TARGET_COL)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required model-ready columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{name} synthetic split is empty.")
    if frame.duplicated(["station_code", "year_month"]).any():
        raise ValueError(f"{name} has duplicate station-month records.")
    if not frame["station_code"].astype(str).str.startswith("SYN-").all():
        raise ValueError(f"{name} contains a non-synthetic station ID.")
    numeric_columns = [*APPROVED_FEATURES, "latitude", "longitude"]
    if target_required:
        numeric_columns.append(TARGET_COL)
    numeric_values = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric_values.isna().any().any() or not np.isfinite(numeric_values.to_numpy()).all():
        raise ValueError(f"{name} contains missing or non-finite numeric values.")
    if not frame["year_month"].astype(str).str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all():
        raise ValueError(f"{name} contains invalid year_month values.")


def write_synthetic_splits(splits: Mapping[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "operational_features"):
        if name not in splits:
            raise ValueError(f"Missing synthetic split: {name}")
        frame = splits[name]
        _validate_model_ready_frame(name, frame, name != "operational_features")
        frame.to_csv(output_dir / f"{name}.csv", index=False)


def train_and_forecast_synthetic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    operational_features: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit the approved estimator and forecast only feature-only operational rows."""
    _validate_model_ready_frame("train", train, target_required=True)
    _validate_model_ready_frame("validation", validation, target_required=True)
    _validate_model_ready_frame(
        "operational_features",
        operational_features,
        target_required=False,
    )
    training_input = train[[*APPROVED_FEATURES, TARGET_COL]].copy()
    model = fit_ridge_forecaster(training_input)
    validation_prediction = model.predict(validation[APPROVED_FEATURES])
    validation_error = validation_prediction - validation[TARGET_COL].to_numpy(dtype=float)
    metrics = {
        "validation_mae_synthetic_units": float(np.mean(np.abs(validation_error))),
        "validation_rmse_synthetic_units": float(np.sqrt(np.mean(validation_error**2))),
        "validation_rows": float(len(validation)),
    }
    forecast_input = operational_features[
        ["station_code", "latitude", "longitude", "year_month", *APPROVED_FEATURES]
    ].copy()
    forecasts = generate_station_forecasts(model, forecast_input)
    if forecasts.empty or not forecasts["station_code"].astype(str).str.startswith("SYN-").all():
        raise ValueError("Synthetic operational forecasting produced no valid synthetic station rows.")
    return forecasts, metrics


def run_synthetic_pipeline(
    output_root: Path,
    seed: int = SYNTHETIC_SEED,
    station_count: int = 49,
    grid_size: int = 6,
) -> tuple[pd.DataFrame, dict[str, float]]:
    raw_dir = output_root / "raw"
    model_ready_dir = output_root / "model_ready"
    raw_sources = generate_synthetic_raw_sources(seed, station_count, grid_size)
    write_synthetic_raw_sources(raw_sources, raw_dir, seed)
    raw_sources = read_synthetic_raw_sources(raw_dir)
    splits = prepare_synthetic_splits(raw_sources)
    write_synthetic_splits(splits, model_ready_dir)
    forecasts, metrics = train_and_forecast_synthetic(
        splits["train"],
        splits["validation"],
        splits["operational_features"],
    )
    forecasts.to_csv(model_ready_dir / "station_forecasts.csv", index=False)
    manifest_path = output_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["row_counts"] = {
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "operational_features": len(splits["operational_features"]),
        "station_forecasts": len(forecasts),
    }
    manifest["validation_metrics"] = metrics
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return forecasts, metrics
