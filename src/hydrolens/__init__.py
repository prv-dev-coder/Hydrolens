"""HydroLens standalone spatial coordinate estimator package."""

from .spatial_estimator import (
    APPROVED_FEATURES,
    EARTH_RADIUS_KM,
    FALLBACK_RADIUS_KM,
    FIXED_RIDGE_ALPHA,
    IDW_POWER,
    MIN_DISTANCE_FLOOR_KM,
    MIN_NEIGHBORS,
    PRIMARY_RADIUS_KM,
    TARGET_COL,
    UNVERIFIED_UNITS,
    estimate_groundwater_at_coordinate,
    fit_ridge_forecaster,
    generate_station_forecasts,
    haversine_distance_km,
)

__all__ = [
    "APPROVED_FEATURES",
    "EARTH_RADIUS_KM",
    "FALLBACK_RADIUS_KM",
    "FIXED_RIDGE_ALPHA",
    "IDW_POWER",
    "MIN_DISTANCE_FLOOR_KM",
    "MIN_NEIGHBORS",
    "PRIMARY_RADIUS_KM",
    "TARGET_COL",
    "UNVERIFIED_UNITS",
    "estimate_groundwater_at_coordinate",
    "fit_ridge_forecaster",
    "generate_station_forecasts",
    "haversine_distance_km",
]
