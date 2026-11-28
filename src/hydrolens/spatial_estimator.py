"""Standalone Spatial Coordinate Estimator for HydroLens (Phase 3 Step 5).

Estimates next-month groundwater level at a user-selected (latitude, longitude)
for a requested forecast origin or target month by applying Inverse-Distance
Weighting (IDW) over prepared station-level forecasts.

Design safeguards:
- Primary configuration: Haversine (R = 6371.0 km), IDW power = 2,
  min_neighbors = 3, primary radius = 10.0 km, fallback radius = 20.0 km
  (disabled by default: `allow_fallback=False`).
- Co-located stations at identical coordinates are aggregated (median) into
  one spatial point before IDW; a safe minimum distance floor (0.05 km) is
  used instead of 1e-6 km clamping.
- Holdout validation mode (`exclude_station_code`) excludes both the target
  station and all co-located records at its coordinates.
- Reliability tiers (`High`, `Medium`, `Low`, `Insufficient Data`) are
  uncalibrated heuristic indicators, not calibrated probabilities.
- Units remain `unverified source units` (never labelled as `mbgl`).
- Available target horizons are determined by forecasts stored in the configured
  database; newer forecasts require upstream feature ingestion and precomputation.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


EARTH_RADIUS_KM = 6371.0
IDW_POWER = 2
MIN_NEIGHBORS = 3
PRIMARY_RADIUS_KM = 10.0
FALLBACK_RADIUS_KM = 20.0
MIN_DISTANCE_FLOOR_KM = 0.05  # Safe 50 m floor to avoid extreme 1e-6 weight spikes

FIXED_RIDGE_ALPHA = 10.0
TARGET_COL = "target_next_month_groundwater_level_value"
APPROVED_FEATURES = [
    "groundwater_level_value",
    "groundwater_lag_1_month_value",
    "rainfall_mm_month",
    "rainfall_lag_1m_mm",
    "rainfall_lag_3m_mm",
    "rainfall_lag_6m_mm",
    "rainfall_3month_sum_mm",
    "rainfall_6month_sum_mm",
    "elevation_m",
    "nearest_lineament_distance_km",
]

UNVERIFIED_UNITS = "unverified source units"
LIMITATIONS_TEXT = (
    "Regional neighborhood indicator only (not an exact site depth). "
    "Does not directly detect underground water, predict borewell success, "
    "or estimate sustainable yield. Groundwater units and datum are unverified."
)

_YM_PATTERN = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


def _shift_year_month(ym: str, delta_months: int) -> str:
    """Shift a validated YYYY-MM string by `delta_months` (+1 or -1)."""
    year_str, month_str = ym.split("-")
    total_months = int(year_str) * 12 + (int(month_str) - 1) + delta_months
    new_year, new_month_zero = divmod(total_months, 12)
    return f"{new_year:04d}-{new_month_zero + 1:02d}"


def _resolve_dates(
    forecast_origin: str | None,
    target_month: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Validate and resolve (forecast_origin, target_month, error_message)."""
    if forecast_origin is None and target_month is None:
        return None, None, "Either forecast_origin or target_month must be provided."

    if forecast_origin is not None:
        if not isinstance(forecast_origin, str) or not _YM_PATTERN.match(forecast_origin):
            return None, None, "forecast_origin must be a YYYY-MM string."

    if target_month is not None:
        if not isinstance(target_month, str) or not _YM_PATTERN.match(target_month):
            return None, None, "target_month must be a YYYY-MM string."

    if forecast_origin is not None and target_month is not None:
        expected_target = _shift_year_month(forecast_origin, 1)
        if target_month != expected_target:
            return (
                None,
                None,
                f"target_month ({target_month}) must be exactly 1 month after "
                f"forecast_origin ({forecast_origin}).",
            )
        return forecast_origin, target_month, None

    if forecast_origin is not None:
        return forecast_origin, _shift_year_month(forecast_origin, 1), None

    # target_month is provided
    return _shift_year_month(target_month, -1), target_month, None


def _is_valid_coordinate(value: Any, min_val: float, max_val: float) -> bool:
    """Return True if value is a finite real number within [min_val, max_val]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return False
    fval = float(value)
    return math.isfinite(fval) and (min_val <= fval <= max_val)


def haversine_distance_km(
    lat1: float,
    lon1: float,
    lats2: np.ndarray,
    lons2: np.ndarray,
) -> np.ndarray:
    """Compute Haversine distance (km) from (lat1, lon1) to arrays (lats2, lons2)."""
    lat1_r = math.radians(lat1)
    lon1_r = math.radians(lon1)
    lats2_r = np.radians(lats2)
    lons2_r = np.radians(lons2)

    dlat = lats2_r - lat1_r
    dlon = lons2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + math.cos(lat1_r) * np.cos(lats2_r) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _build_empty_result(
    status: str,
    forecast_origin: str | None,
    target_month: str | None,
    fallback_activated: bool = False,
    radius_used_km: float | None = None,
    n_neighbors_used: int = 0,
    nearest_neighbor_km: float | None = None,
    farthest_neighbor_km: float | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    """Construct a standardized structured result for non-ok statuses."""
    limitations = LIMITATIONS_TEXT if not error_detail else f"{error_detail} {LIMITATIONS_TEXT}"
    return {
        "status": status,
        "estimated_groundwater_value": None,
        "units": UNVERIFIED_UNITS,
        "forecast_origin": forecast_origin,
        "target_month": target_month,
        "reliability_tier": "Insufficient Data",
        "n_neighbors_used": n_neighbors_used,
        "nearest_neighbor_km": nearest_neighbor_km,
        "farthest_neighbor_km": farthest_neighbor_km,
        "neighbor_disagreement_std": None,
        "radius_used_km": radius_used_km,
        "fallback_activated": fallback_activated,
        "limitations": limitations,
    }


def _classify_reliability_tier(
    n_neighbors: int,
    nearest_km: float,
    farthest_km: float,
    neighbor_std: float,
    fallback_activated: bool,
) -> str:
    """Assign heuristic reliability tier in strict deterministic order.

    1. Fewer than 3 neighbors -> Insufficient Data
    2. Fallback activated -> Low
    3. All High criteria satisfied -> High
    4. Any Low condition satisfied -> Low
    5. Otherwise -> Medium
    """
    if n_neighbors < MIN_NEIGHBORS:
        return "Insufficient Data"
    if fallback_activated:
        return "Low"
    if (
        n_neighbors >= 5
        and nearest_km <= 3.0
        and farthest_km <= 10.0
        and neighbor_std <= 15.0
    ):
        return "High"
    if nearest_km > 6.0 or farthest_km > 10.0 or neighbor_std > 30.0:
        return "Low"
    return "Medium"


def estimate_groundwater_at_coordinate(
    latitude: float,
    longitude: float,
    station_forecasts: pd.DataFrame,
    forecast_origin: str | None = None,
    target_month: str | None = None,
    allow_fallback: bool = False,
    exclude_station_code: str | None = None,
) -> dict[str, Any]:
    """Estimate next-month groundwater level at a coordinate from station forecasts.

    Parameters
    ----------
    latitude, longitude : float
        Query WGS84 coordinates.
    station_forecasts : pd.DataFrame
        Prepared station-level forecasts containing columns:
        `station_code`, `latitude`, `longitude`, `forecast_origin`,
        and `predicted_groundwater_value`.
    forecast_origin : str, optional
        Forecast origin month (`YYYY-MM`).
    target_month : str, optional
        Target month (`YYYY-MM`, 1 month after `forecast_origin`).
    allow_fallback : bool, default False
        If True, activates the 20 km fallback (`Low` reliability) ONLY when
        fewer than 3 eligible spatial points exist within 10 km.
    exclude_station_code : str, optional
        For holdout validation: excludes this station and all co-located records
        at its coordinates from the neighbor pool.
    """
    # 1. Input validation
    if not _is_valid_coordinate(latitude, -90.0, 90.0):
        return _build_empty_result(
            "invalid_input",
            forecast_origin if isinstance(forecast_origin, str) else None,
            target_month if isinstance(target_month, str) else None,
            error_detail="Invalid latitude: must be a finite number in [-90, 90].",
        )
    if not _is_valid_coordinate(longitude, -180.0, 180.0):
        return _build_empty_result(
            "invalid_input",
            forecast_origin if isinstance(forecast_origin, str) else None,
            target_month if isinstance(target_month, str) else None,
            error_detail="Invalid longitude: must be a finite number in [-180, 180].",
        )

    origin_ym, target_ym, date_err = _resolve_dates(forecast_origin, target_month)
    if date_err is not None:
        return _build_empty_result(
            "invalid_input",
            None,
            None,
            error_detail=date_err,
        )

    required_cols = {
        "station_code",
        "latitude",
        "longitude",
        "forecast_origin",
        "predicted_groundwater_value",
    }
    if not isinstance(station_forecasts, pd.DataFrame) or not required_cols.issubset(
        station_forecasts.columns
    ):
        return _build_empty_result(
            "invalid_input",
            origin_ym,
            target_ym,
            error_detail=f"station_forecasts must be a DataFrame containing {sorted(required_cols)}.",
        )

    # 2. Filter to requested forecast_origin and valid finite station forecasts
    df_origin = station_forecasts[station_forecasts["forecast_origin"] == origin_ym].copy()
    if df_origin.empty:
        return _build_empty_result("no_forecast_for_month", origin_ym, target_ym)

    df_origin["station_code"] = df_origin["station_code"].astype(str)
    df_origin = df_origin[
        df_origin["station_code"].notna()
        & (df_origin["station_code"] != "nan")
        & np.isfinite(pd.to_numeric(df_origin["latitude"], errors="coerce"))
        & np.isfinite(pd.to_numeric(df_origin["longitude"], errors="coerce"))
        & np.isfinite(pd.to_numeric(df_origin["predicted_groundwater_value"], errors="coerce"))
    ].copy()

    if df_origin.empty:
        return _build_empty_result("no_forecast_for_month", origin_ym, target_ym)

    df_origin["latitude"] = df_origin["latitude"].astype(float)
    df_origin["longitude"] = df_origin["longitude"].astype(float)
    df_origin["predicted_groundwater_value"] = df_origin["predicted_groundwater_value"].astype(float)

    # Deduplicate repeated records for the same station_code at this forecast_origin
    df_origin = (
        df_origin.groupby("station_code", as_index=False)
        .agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            predicted_groundwater_value=("predicted_groundwater_value", "median"),
        )
    )

    # 3. Holdout leakage safeguard: exclude target station and any co-located records
    if exclude_station_code is not None:
        excl_code = str(exclude_station_code)
        target_rows = df_origin[df_origin["station_code"] == excl_code]
        if not target_rows.empty:
            excl_coords = set(zip(target_rows["latitude"], target_rows["longitude"]))
            colocated_mask = df_origin.apply(
                lambda r: (r["latitude"], r["longitude"]) in excl_coords, axis=1
            )
            df_origin = df_origin[(df_origin["station_code"] != excl_code) & (~colocated_mask)]
        else:
            df_origin = df_origin[df_origin["station_code"] != excl_code]

    if df_origin.empty:
        return _build_empty_result("insufficient_nearby_data", origin_ym, target_ym)

    # 4. Aggregate co-located stations at identical (latitude, longitude) using median
    spatial_points = (
        df_origin.groupby(["latitude", "longitude"], as_index=False)
        .agg(predicted_groundwater_value=("predicted_groundwater_value", "median"))
    )

    # 5. Compute Haversine distances and apply 10 km primary / 20 km fallback
    dists_all = haversine_distance_km(
        float(latitude),
        float(longitude),
        spatial_points["latitude"].to_numpy(),
        spatial_points["longitude"].to_numpy(),
    )
    vals_all = spatial_points["predicted_groundwater_value"].to_numpy()

    mask_10 = dists_all <= PRIMARY_RADIUS_KM
    n_10 = int(mask_10.sum())

    if n_10 >= MIN_NEIGHBORS:
        selected_dists = dists_all[mask_10]
        selected_vals = vals_all[mask_10]
        radius_used = PRIMARY_RADIUS_KM
        fallback_activated = False
    elif allow_fallback:
        mask_20 = dists_all <= FALLBACK_RADIUS_KM
        n_20 = int(mask_20.sum())
        if n_20 >= MIN_NEIGHBORS:
            selected_dists = dists_all[mask_20]
            selected_vals = vals_all[mask_20]
            radius_used = FALLBACK_RADIUS_KM
            fallback_activated = True
        else:
            return _build_empty_result(
                "insufficient_nearby_data",
                origin_ym,
                target_ym,
                fallback_activated=False,
                radius_used_km=FALLBACK_RADIUS_KM,
                n_neighbors_used=n_20,
                nearest_neighbor_km=round(float(dists_all[mask_20].min()), 4) if n_20 > 0 else None,
                farthest_neighbor_km=round(float(dists_all[mask_20].max()), 4) if n_20 > 0 else None,
            )
    else:
        return _build_empty_result(
            "insufficient_nearby_data",
            origin_ym,
            target_ym,
            fallback_activated=False,
            radius_used_km=PRIMARY_RADIUS_KM,
            n_neighbors_used=n_10,
            nearest_neighbor_km=round(float(dists_all[mask_10].min()), 4) if n_10 > 0 else None,
            farthest_neighbor_km=round(float(dists_all[mask_10].max()), 4) if n_10 > 0 else None,
        )

    # 6. Safe IDW weighting (using 0.05 km floor, never 1e-6 km)
    safe_dists = np.maximum(selected_dists, MIN_DISTANCE_FLOOR_KM)
    weights = 1.0 / (safe_dists ** IDW_POWER)
    estimate = float(np.sum(weights * selected_vals) / np.sum(weights))

    n_used = int(len(selected_vals))
    nearest_km = float(selected_dists.min())
    farthest_km = float(selected_dists.max())
    neighbor_std = float(np.std(selected_vals, ddof=1))

    tier = _classify_reliability_tier(
        n_neighbors=n_used,
        nearest_km=nearest_km,
        farthest_km=farthest_km,
        neighbor_std=neighbor_std,
        fallback_activated=fallback_activated,
    )

    return {
        "status": "ok",
        "estimated_groundwater_value": round(estimate, 4),
        "units": UNVERIFIED_UNITS,
        "forecast_origin": origin_ym,
        "target_month": target_ym,
        "reliability_tier": tier,
        "n_neighbors_used": n_used,
        "nearest_neighbor_km": round(nearest_km, 4),
        "farthest_neighbor_km": round(farthest_km, 4),
        "neighbor_disagreement_std": round(neighbor_std, 4),
        "radius_used_km": radius_used,
        "fallback_activated": fallback_activated,
        "limitations": LIMITATIONS_TEXT,
    }


def fit_ridge_forecaster(train_df: pd.DataFrame) -> Pipeline:
    """Fit approved StandardScaler + Ridge(alpha=10.0); validate production split when present."""
    if "temporal_split" in train_df.columns:
        splits = set(train_df["temporal_split"].unique())
        if splits != {"train_2016_2022"}:
            raise ValueError(
                f"Approved training window is strictly 'train_2016_2022'; got {splits}."
            )

    missing = [c for c in APPROVED_FEATURES + [TARGET_COL] if c not in train_df.columns]
    if missing:
        raise ValueError(f"Missing required training columns: {missing}")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=FIXED_RIDGE_ALPHA)),
        ]
    )
    pipeline.fit(train_df[APPROVED_FEATURES], train_df[TARGET_COL])
    return pipeline


def generate_station_forecasts(
    ridge_pipeline: Pipeline,
    prepared_df: pd.DataFrame,
) -> pd.DataFrame:
    """Adapter that generates station_forecasts from prepared 10-feature records."""
    if "temporal_split" in prepared_df.columns and (prepared_df["temporal_split"] == "test_2024").any():
        raise ValueError("test_2024 rows must not be passed into this adapter.")

    required = ["station_code", "latitude", "longitude", "year_month"] + APPROVED_FEATURES
    missing = [c for c in required if c not in prepared_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for station forecast generation: {missing}")

    valid_df = prepared_df.dropna(subset=["latitude", "longitude"] + APPROVED_FEATURES).copy()
    preds = ridge_pipeline.predict(valid_df[APPROVED_FEATURES])

    return pd.DataFrame(
        {
            "station_code": valid_df["station_code"].astype(str),
            "latitude": valid_df["latitude"].astype(float),
            "longitude": valid_df["longitude"].astype(float),
            "forecast_origin": valid_df["year_month"].astype(str),
            "predicted_groundwater_value": preds.astype(float),
        }
    )
