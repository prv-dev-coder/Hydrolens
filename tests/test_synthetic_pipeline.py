from __future__ import annotations

from copy import deepcopy

import pandas as pd

from hydrolens.spatial_estimator import APPROVED_FEATURES, TARGET_COL
from hydrolens.synthetic_pipeline import (
    SYNTHETIC_SEED,
    generate_synthetic_raw_sources,
    prepare_synthetic_splits,
    train_and_forecast_synthetic,
)


def test_synthetic_pipeline_is_reproducible_temporal_and_feature_only():
    sources = generate_synthetic_raw_sources(
        seed=SYNTHETIC_SEED,
        station_count=9,
        grid_size=3,
        end_month="2024-01",
    )
    repeated = generate_synthetic_raw_sources(
        seed=SYNTHETIC_SEED,
        station_count=9,
        grid_size=3,
        end_month="2024-01",
    )
    for source_name in sources:
        pd.testing.assert_frame_equal(sources[source_name], repeated[source_name])

    splits = prepare_synthetic_splits(sources)
    train = splits["train"]
    validation = splits["validation"]
    operational = splits["operational_features"]
    assert set(APPROVED_FEATURES).issubset(train.columns)
    assert TARGET_COL in train.columns and TARGET_COL in validation.columns
    assert TARGET_COL not in operational.columns
    assert train["year_month"].max() == "2022-11"
    assert validation["year_month"].min() == "2022-12"
    assert validation["year_month"].max() == "2023-11"
    assert operational["year_month"].min() == "2024-01"
    assert operational["year_month"].max() == "2024-01"
    assert train["station_code"].str.startswith("SYN-").all()

    forecasts, metrics = train_and_forecast_synthetic(train, validation, operational)
    assert len(forecasts) == len(operational)
    assert forecasts["forecast_origin"].eq("2024-01").all()
    assert forecasts["station_code"].str.startswith("SYN-").all()
    assert metrics["validation_rows"] == len(validation)

    changed_future = deepcopy(sources)
    groundwater = changed_future["monthly_groundwater"]
    groundwater.loc[groundwater["year_month"] > "2024-01", "groundwater_level_value"] += 500
    rainfall = changed_future["daily_rainfall"]
    rainfall.loc[rainfall["date"] > "2024-01-31", "rainfall_mm"] += 500
    changed_operational = prepare_synthetic_splits(changed_future)["operational_features"]
    original_january = operational.loc[operational["year_month"] == "2024-01"].sort_values(
        "station_code"
    )
    changed_january = changed_operational.loc[
        changed_operational["year_month"] == "2024-01"
    ].sort_values("station_code")
    pd.testing.assert_frame_equal(
        original_january[["station_code", *APPROVED_FEATURES]].reset_index(drop=True),
        changed_january[["station_code", *APPROVED_FEATURES]].reset_index(drop=True),
    )
