"""Automated tests for the HydroLens standalone spatial coordinate estimator.

All tests use synthetic fixtures and permitted `train_2016_2022` /
`validation_2023` records only. `test_2024` is NEVER accessed or used.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from hydrolens.spatial_estimator import (
    UNVERIFIED_UNITS,
    estimate_groundwater_at_coordinate,
    fit_ridge_forecaster,
    generate_station_forecasts,
)


BASE_LAT = 12.9716
BASE_LON = 77.5946
# ~0.009 deg latitude ~= 1.0 km
DEG_PER_KM_LAT = 1.0 / 111.195


def _make_station(
    code: str,
    dlat_km: float,
    dlon_km: float,
    val: float,
    origin: str = "2023-05",
) -> dict:
    """Create a synthetic station forecast record offset by (dlat_km, dlon_km)."""
    return {
        "station_code": code,
        "latitude": BASE_LAT + dlat_km * DEG_PER_KM_LAT,
        "longitude": BASE_LON + dlon_km * DEG_PER_KM_LAT / np.cos(np.radians(BASE_LAT)),
        "forecast_origin": origin,
        "predicted_groundwater_value": val,
    }


@pytest.fixture
def dense_synthetic_forecasts() -> pd.DataFrame:
    """5 stations within 3 km with low disagreement (std <= 15) -> High tier."""
    rows = [
        _make_station("S1", 1.0, 0.0, 20.0),
        _make_station("S2", 0.0, 1.5, 22.0),
        _make_station("S3", -2.0, 0.0, 24.0),
        _make_station("S4", 0.0, -2.5, 21.0),
        _make_station("S5", 2.0, 2.0, 23.0),
    ]
    return pd.DataFrame(rows)


def test_1_valid_coordinate_returns_structured_estimate(dense_synthetic_forecasts):
    res = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, dense_synthetic_forecasts, forecast_origin="2023-05"
    )
    expected_keys = {
        "status",
        "estimated_groundwater_value",
        "units",
        "forecast_origin",
        "target_month",
        "reliability_tier",
        "n_neighbors_used",
        "nearest_neighbor_km",
        "farthest_neighbor_km",
        "neighbor_disagreement_std",
        "radius_used_km",
        "fallback_activated",
        "limitations",
    }
    assert set(res.keys()) == expected_keys
    assert res["status"] == "ok"
    assert isinstance(res["estimated_groundwater_value"], float)
    assert res["units"] == UNVERIFIED_UNITS
    assert "mbgl" not in res["units"].lower()
    assert res["forecast_origin"] == "2023-05"
    assert res["target_month"] == "2023-06"
    assert res["reliability_tier"] == "High"
    assert res["n_neighbors_used"] == 5
    assert res["radius_used_km"] == 10.0
    assert res["fallback_activated"] is False


@pytest.mark.parametrize("bad_lat,bad_lon", [(-90.1, 77.5), (90.1, 77.5), (12.9, -180.1), (12.9, 180.1), ("12.9", 77.5), (True, 77.5)])
def test_2_invalid_latitude_and_longitude(dense_synthetic_forecasts, bad_lat, bad_lon):
    res = estimate_groundwater_at_coordinate(
        bad_lat, bad_lon, dense_synthetic_forecasts, forecast_origin="2023-05"
    )
    assert res["status"] == "invalid_input"
    assert res["estimated_groundwater_value"] is None


@pytest.mark.parametrize("bad_lat,bad_lon", [(float("nan"), 77.5), (12.9, float("nan")), (float("inf"), 77.5), (12.9, float("-inf"))])
def test_3_nan_and_infinite_coordinates(dense_synthetic_forecasts, bad_lat, bad_lon):
    res = estimate_groundwater_at_coordinate(
        bad_lat, bad_lon, dense_synthetic_forecasts, forecast_origin="2023-05"
    )
    assert res["status"] == "invalid_input"
    assert res["estimated_groundwater_value"] is None


@pytest.mark.parametrize("bad_date", ["2023/05", "2023-13", "2023-00", "23-05", "2023-05-01", 202305])
def test_4_invalid_date_format(dense_synthetic_forecasts, bad_date):
    res = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, dense_synthetic_forecasts, forecast_origin=bad_date
    )
    assert res["status"] == "invalid_input"
    assert res["estimated_groundwater_value"] is None


def test_5_forecast_origin_and_target_month_mapping(dense_synthetic_forecasts):
    # Provide only target_month -> resolves forecast_origin = 2023-05 (including year boundary)
    res_target_only = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, dense_synthetic_forecasts, target_month="2023-06"
    )
    assert res_target_only["status"] == "ok"
    assert res_target_only["forecast_origin"] == "2023-05"
    assert res_target_only["target_month"] == "2023-06"

    # Year boundary check: forecast_origin=2022-12 -> target_month=2023-01
    df_dec = dense_synthetic_forecasts.copy()
    df_dec["forecast_origin"] = "2022-12"
    res_dec = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df_dec, forecast_origin="2022-12"
    )
    assert res_dec["target_month"] == "2023-01"


def test_6_mismatched_origin_and_target_month(dense_synthetic_forecasts):
    res = estimate_groundwater_at_coordinate(
        BASE_LAT,
        BASE_LON,
        dense_synthetic_forecasts,
        forecast_origin="2023-05",
        target_month="2023-07",
    )
    assert res["status"] == "invalid_input"
    assert res["estimated_groundwater_value"] is None


@pytest.mark.parametrize("n_keep", [0, 1, 2])
def test_7_zero_one_two_neighbors_returns_insufficient_data(dense_synthetic_forecasts, n_keep):
    if n_keep == 0:
        # Query far away (100 km north)
        res = estimate_groundwater_at_coordinate(
            BASE_LAT + 1.0, BASE_LON, dense_synthetic_forecasts, forecast_origin="2023-05"
        )
    else:
        res = estimate_groundwater_at_coordinate(
            BASE_LAT, BASE_LON, dense_synthetic_forecasts.iloc[:n_keep], forecast_origin="2023-05"
        )
    assert res["status"] == "insufficient_nearby_data"
    assert res["estimated_groundwater_value"] is None
    assert res["reliability_tier"] == "Insufficient Data"


def test_8_three_or_more_neighbors_within_10km(dense_synthetic_forecasts):
    res = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, dense_synthetic_forecasts.iloc[:3], forecast_origin="2023-05"
    )
    assert res["status"] == "ok"
    assert res["n_neighbors_used"] == 3
    assert res["radius_used_km"] == 10.0


def test_9_10_11_fallback_behavior_and_low_reliability():
    # 2 neighbors within 10 km, 2 more between 12 and 16 km
    df = pd.DataFrame(
        [
            _make_station("S1", 2.0, 0.0, 20.0),
            _make_station("S2", 0.0, 2.0, 22.0),
            _make_station("S3", 12.0, 0.0, 24.0),
            _make_station("S4", 0.0, 15.0, 25.0),
        ]
    )
    # Test 9: Fallback disabled by default
    res_default = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df, forecast_origin="2023-05"
    )
    assert res_default["status"] == "insufficient_nearby_data"
    assert res_default["estimated_groundwater_value"] is None
    assert res_default["fallback_activated"] is False

    # Test 10 & 11: Fallback activates only when enabled and is always Low reliability
    res_fb = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df, forecast_origin="2023-05", allow_fallback=True
    )
    assert res_fb["status"] == "ok"
    assert res_fb["fallback_activated"] is True
    assert res_fb["radius_used_km"] == 20.0
    assert res_fb["n_neighbors_used"] == 4
    assert res_fb["reliability_tier"] == "Low"


def test_12_duplicate_station_coordinates_do_not_dominate_idw():
    # 5 co-located stations at (1 km, 0 km) with value=100, plus 2 distinct stations at (1 km) with value=10
    rows = [_make_station(f"DUP_{i}", 1.0, 0.0, 100.0) for i in range(5)]
    rows.append(_make_station("S_A", 0.0, 1.0, 10.0))
    rows.append(_make_station("S_B", -1.0, 0.0, 10.0))
    df = pd.DataFrame(rows)

    res = estimate_groundwater_at_coordinate(BASE_LAT, BASE_LON, df, forecast_origin="2023-05")
    assert res["status"] == "ok"
    # Co-located DUP_0..4 collapse into 1 spatial point -> 3 spatial points total
    assert res["n_neighbors_used"] == 3
    # Equal 1 km distances -> equal weights -> (100 + 10 + 10) / 3 = 40.0 (not ~74 from 5x weighting)
    assert res["estimated_groundwater_value"] == pytest.approx(40.0, abs=0.2)


def test_13_exact_station_coordinate_behavior(dense_synthetic_forecasts):
    # Query exactly at S1's coordinate: uses safe 0.05 km floor (no ZeroDivisionError, no 1e12 spike)
    s1_lat = float(dense_synthetic_forecasts.loc[0, "latitude"])
    s1_lon = float(dense_synthetic_forecasts.loc[0, "longitude"])
    res = estimate_groundwater_at_coordinate(
        s1_lat, s1_lon, dense_synthetic_forecasts, forecast_origin="2023-05"
    )
    assert res["status"] == "ok"
    assert res["nearest_neighbor_km"] == 0.0
    assert np.isfinite(res["estimated_groundwater_value"])


def test_14_missing_station_forecasts_are_excluded():
    df = pd.DataFrame(
        [
            _make_station("S1", 1.0, 0.0, 20.0),
            _make_station("S2", 0.0, 1.0, np.nan),
            _make_station("S3", -1.0, 0.0, float("inf")),
            _make_station("S4", 0.0, -1.0, 24.0),
        ]
    )
    # Only S1 and S4 are valid -> 2 neighbors -> insufficient_nearby_data
    res = estimate_groundwater_at_coordinate(BASE_LAT, BASE_LON, df, forecast_origin="2023-05")
    assert res["status"] == "insufficient_nearby_data"
    assert res["n_neighbors_used"] == 2

    # Requested month with no rows -> no_forecast_for_month
    res_none = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df, forecast_origin="2023-08"
    )
    assert res_none["status"] == "no_forecast_for_month"


def test_15_reliability_tier_boundary_conditions():
    # Case A: nearest <= 6, farthest <= 10, n >= 5, BUT neighbor_std > 30 -> MUST be Low
    df_high_std = pd.DataFrame(
        [
            _make_station("S1", 1.0, 0.0, 10.0),
            _make_station("S2", 0.0, 1.0, 10.0),
            _make_station("S3", -1.0, 0.0, 90.0),
            _make_station("S4", 0.0, -1.0, 90.0),
            _make_station("S5", 2.0, 0.0, 50.0),
        ]
    )
    res_high_std = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df_high_std, forecast_origin="2023-05"
    )
    assert res_high_std["neighbor_disagreement_std"] > 30.0
    assert res_high_std["reliability_tier"] == "Low"

    # Case B: nearest=2.0, farthest=4.0, std <= 15, but only n=4 (< 5) -> Medium
    df_med = pd.DataFrame(
        [
            _make_station("S1", 2.0, 0.0, 20.0),
            _make_station("S2", 0.0, 2.0, 22.0),
            _make_station("S3", -4.0, 0.0, 24.0),
            _make_station("S4", 0.0, -3.0, 21.0),
        ]
    )
    res_med = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df_med, forecast_origin="2023-05"
    )
    assert res_med["reliability_tier"] == "Medium"

    # Case C: n=5, nearest=3.5 (> 3.0 and <= 6.0), farthest=5.5, std <= 15 -> Medium
    df_med2 = pd.DataFrame(
        [
            _make_station("S1", 3.5, 0.0, 20.0),
            _make_station("S2", 0.0, 4.0, 22.0),
            _make_station("S3", -4.5, 0.0, 24.0),
            _make_station("S4", 0.0, -5.0, 21.0),
            _make_station("S5", 5.5, 0.0, 23.0),
        ]
    )
    res_med2 = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df_med2, forecast_origin="2023-05"
    )
    assert res_med2["nearest_neighbor_km"] > 3.0
    assert res_med2["reliability_tier"] == "Medium"

    # Case D: n=5, std <= 15, farthest <= 10, BUT nearest > 6.0 -> Low
    df_far_nearest = pd.DataFrame(
        [
            _make_station("S1", 6.5, 0.0, 20.0),
            _make_station("S2", 0.0, 7.0, 22.0),
            _make_station("S3", -7.5, 0.0, 24.0),
            _make_station("S4", 0.0, -8.0, 21.0),
            _make_station("S5", 8.5, 0.0, 23.0),
        ]
    )
    res_far = estimate_groundwater_at_coordinate(
        BASE_LAT, BASE_LON, df_far_nearest, forecast_origin="2023-05"
    )
    assert res_far["nearest_neighbor_km"] > 6.0
    assert res_far["reliability_tier"] == "Low"


def test_16_no_held_out_or_colocated_station_leakage():
    # TARGET shares exact coordinates with LEAK_DUP (value=999.0), while true neighbors have ~20.0
    df = pd.DataFrame(
        [
            _make_station("TARGET", 0.0, 0.0, 999.0),
            _make_station("LEAK_DUP", 0.0, 0.0, 999.0),
            _make_station("N1", 2.0, 0.0, 20.0),
            _make_station("N2", 0.0, 2.0, 21.0),
            _make_station("N3", -2.0, 0.0, 19.0),
        ]
    )
    res = estimate_groundwater_at_coordinate(
        BASE_LAT,
        BASE_LON,
        df,
        forecast_origin="2023-05",
        exclude_station_code="TARGET",
    )
    assert res["status"] == "ok"
    assert res["n_neighbors_used"] == 3
    assert res["estimated_groundwater_value"] == pytest.approx(20.0, abs=0.5)


def test_17_no_use_of_test_2024_and_validation_2023_adapter():
    data_path = Path("data/preprocessed/11_model_ready_train_validation_test.csv")
    if not data_path.exists():
        pytest.skip("Preprocessed CSV not present.")

    # Load ONLY train_2016_2022 and validation_2023; test_2024 is excluded immediately
    df = pd.read_csv(data_path, dtype={"station_code": str})
    df_allowed = df[df["temporal_split"].isin(["train_2016_2022", "validation_2023"])].copy()

    # Adapter must reject test_2024 if ever passed
    df_fake_2024 = df_allowed.head(2).copy()
    df_fake_2024["temporal_split"] = "test_2024"
    with pytest.raises(ValueError, match="train_2016_2022"):
        fit_ridge_forecaster(df_fake_2024)

    train_df = df_allowed[df_allowed["temporal_split"] == "train_2016_2022"]
    val_df = df_allowed[df_allowed["temporal_split"] == "validation_2023"]

    model = fit_ridge_forecaster(train_df)
    with pytest.raises(ValueError, match="test_2024"):
        generate_station_forecasts(model, df_fake_2024)

    station_forecasts = generate_station_forecasts(model, val_df)
    sample_row = val_df.iloc[0]
    res = estimate_groundwater_at_coordinate(
        float(sample_row["latitude"]),
        float(sample_row["longitude"]),
        station_forecasts,
        forecast_origin=str(sample_row["year_month"]),
        exclude_station_code=str(sample_row["station_code"]),
    )
    assert res["status"] in {"ok", "insufficient_nearby_data"}
    assert res["units"] == UNVERIFIED_UNITS
