"""Phase 3 — Step 2: Two-Stage Spatial Forecast Validation for HydroLens.

Validates estimating next-month groundwater level at a held-out coordinate by
combining:
  Stage 1: Station-level Ridge Regression (alpha=10) next-month forecasts
           fit strictly on `train_2016_2022` using the 10 approved predictors.
  Stage 2: Inverse-Distance Weighting (IDW) over neighboring stations' Stage-1
           forecasts at the same forecast origin (`year_month`), excluding the
           held-out target station completely.

Mandatory safeguards:
- `test_2024` is dropped immediately and kept completely untouched.
- `station_code` is read as text (`str`).
- Coordinates (`latitude`, `longitude`) are used ONLY for Haversine distances.
- Held-out station's own observations, target label, and own Ridge forecast
  are NEVER used in its two-stage spatial estimate.
- Metrics are reported in unverified source groundwater units (not mbgl).

Usage:
    python scripts/validate_two_stage_spatial_forecast.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/preprocessed/11_model_ready_train_validation_test.csv")
TARGET_COL = "target_next_month_groundwater_level_value"

# Approved 10 predictors from MODEL_FEATURES_AND_SPLIT_GUIDE.md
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

REQUIRED_COLS = [
    "station_code",
    "latitude",
    "longitude",
    "month_start",
    "year_month",
    "target_month",
    "temporal_split",
    TARGET_COL,
] + APPROVED_FEATURES

FIXED_RIDGE_ALPHA = 10.0
EARTH_RADIUS_KM = 6371.0

# Spatial configurations: IDW power 1 & 2, min_neighbors=3, max_km 10 (primary) & 20 (fallback)
SPATIAL_CONFIGS = [
    (1, 3, 10.0),
    (1, 3, 20.0),
    (2, 3, 10.0),
    (2, 3, 20.0),
]


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (km)."""
    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_train_and_val(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load dataset, verify columns, and return train_2016_2022 and validation_2023 only."""
    if not path.exists():
        print(f"ERROR: Dataset not found at {path.resolve()}")
        sys.exit(1)

    df = pd.read_csv(path, dtype={"station_code": str})
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}")
        sys.exit(1)

    # Drop test_2024 immediately — it must remain completely untouched
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()

    null_check = train_df[APPROVED_FEATURES + [TARGET_COL]].isna().sum().sum()
    null_check += val_df[APPROVED_FEATURES + [TARGET_COL, "latitude", "longitude"]].isna().sum().sum()
    if null_check > 0:
        print("ERROR: Unexpected missing values in features, target, or coordinates.")
        sys.exit(1)

    return train_df, val_df


def run_two_stage_loso(
    val_df: pd.DataFrame,
    power: int,
    min_neighbors: int,
    max_distance_km: float,
) -> pd.DataFrame:
    """Combine neighbor Stage-1 Ridge forecasts via LOSO IDW at each forecast origin."""
    records = []

    for ym, grp in val_df.groupby("year_month", sort=True):
        stations = grp["station_code"].to_numpy()
        lats = grp["latitude"].to_numpy()
        lons = grp["longitude"].to_numpy()
        actual_next = grp[TARGET_COL].to_numpy()
        persist_pred = grp["groundwater_level_value"].to_numpy()
        ridge_self = grp["ridge_pred"].to_numpy()
        seen_flag = grp["seen_in_train"].to_numpy()
        target_ym = grp["target_month"].str.slice(0, 7).to_numpy()

        dist_mat = haversine_matrix_km(lats, lons)

        for i in range(len(grp)):
            # Exclude held-out target station completely from neighbor pool
            other_mask = stations != stations[i]
            dists = dist_mat[i, other_mask]
            neighbor_forecasts = ridge_self[other_mask]

            within = dists <= max_distance_km
            valid_dists = dists[within]
            valid_forecasts = neighbor_forecasts[within]
            n_neighbors = int(len(valid_forecasts))

            if n_neighbors < min_neighbors:
                spatial_pred = np.nan
                nearest_km = float(valid_dists.min()) if n_neighbors > 0 else np.nan
            else:
                safe_dists = np.maximum(valid_dists, 1e-6)
                weights = 1.0 / (safe_dists ** power)
                spatial_pred = float(np.sum(weights * valid_forecasts) / np.sum(weights))
                nearest_km = float(valid_dists.min())

            records.append(
                {
                    "forecast_origin": ym,
                    "target_month": target_ym[i],
                    "station_code": stations[i],
                    "seen_in_train": bool(seen_flag[i]),
                    "actual_next": float(actual_next[i]),
                    "two_stage_pred": spatial_pred,
                    "persistence_self": float(persist_pred[i]),
                    "ridge_self_diag": float(ridge_self[i]),
                    "n_neighbors": n_neighbors,
                    "nearest_km": nearest_km,
                }
            )

    return pd.DataFrame(records)


def calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, MedAE, and R^2."""
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
    }


def print_breakdown_line(label: str, m: dict[str, float]) -> None:
    print(
        f"    {label:<28} | n={m['n']:>5,} | "
        f"MAE={m['mae']:7.3f} | RMSE={m['rmse']:7.3f} | "
        f"MedAE={m['medae']:7.3f} | R2={m['r2']:7.3f}"
    )


def main() -> None:
    """Run Phase 3 Step 2 two-stage spatial forecast validation."""
    print("=" * 100)
    print("HYDROLENS PHASE 3 — STEP 2: TWO-STAGE SPATIAL FORECAST VALIDATION (validation_2023)")
    print("=" * 100)

    train_df, val_df = load_train_and_val(DATA_PATH)
    train_stations = set(train_df["station_code"].unique())
    val_df["seen_in_train"] = val_df["station_code"].isin(train_stations)

    print(f"Train split (2016-2022): {len(train_df):,} rows ({len(train_stations)} stations)")
    print(
        f"Val split   (2023)     : {len(val_df):,} rows ({val_df['station_code'].nunique()} stations) | "
        f"Origins: {val_df['year_month'].min()} to {val_df['year_month'].max()} | "
        f"Targets: {val_df['target_month'].min()[:7]} to {val_df['target_month'].max()[:7]}"
    )
    print("Safeguard: test_2024 was dropped on load and kept completely untouched.")

    # Stage 1: Fit Ridge (alpha=10) strictly on train_2016_2022 and forecast validation_2023
    ridge_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=FIXED_RIDGE_ALPHA)),
        ]
    )
    ridge_pipe.fit(train_df[APPROVED_FEATURES], train_df[TARGET_COL])
    val_df["ridge_pred"] = ridge_pipe.predict(val_df[APPROVED_FEATURES])

    # Diagnostic baselines on all 1,401 validation rows (using held-out station's own data)
    print("\n--- Station-Level Baselines on All validation_2023 Rows (n=1,401) ---")
    print_breakdown_line(
        "Persistence (held-out stn)",
        calc_metrics(val_df[TARGET_COL], val_df["groundwater_level_value"]),
    )
    print_breakdown_line(
        "Ridge self [DIAGNOSTIC ONLY]",
        calc_metrics(val_df[TARGET_COL], val_df["ridge_pred"]),
    )

    # Stage 2: Two-stage spatial IDW validation across the 4 configurations
    print("\n" + "=" * 100)
    print("TWO-STAGE COORDINATE FORECAST COMPARISON (validation_2023)")
    print("=" * 100)
    print(
        f"  {'Power':>5} | {'MinN':>4} | {'MaxKm':>5} | {'Evaluable':>13} | "
        f"{'Cov%':>6} | {'Insuff%':>7} | {'MAE':>7} | {'RMSE':>7} | {'MedAE':>7} | {'R2':>7}"
    )
    print("-" * 100)

    run_tables = {}
    for p, min_n, max_km in SPATIAL_CONFIGS:
        res_df = run_two_stage_loso(val_df, p, min_n, max_km)
        run_tables[(p, min_n, max_km)] = res_df
        total_n = len(res_df)
        eval_df = res_df.dropna(subset=["two_stage_pred"])
        eval_n = len(eval_df)
        cov_pct = 100.0 * eval_n / total_n
        m = calc_metrics(eval_df["actual_next"], eval_df["two_stage_pred"])
        print(
            f"  {p:>5} | {min_n:>4} | {max_km:>5.0f} | {eval_n:>5,}/{total_n:<7,} | "
            f"{cov_pct:>5.1f}% | {100.0 - cov_pct:>6.1f}% | "
            f"{m['mae']:>7.3f} | {m['rmse']:>7.3f} | {m['medae']:>7.3f} | {m['r2']:>7.3f}"
        )

    # Detailed breakdowns for primary (p=2, min_n=3, max_km=10) & fallback (p=2, min_n=3, max_km=20)
    for cfg_label, cfg in [
        ("PRIMARY (power=2, min_n=3, max_km=10)", (2, 3, 10.0)),
        ("FALLBACK (power=2, min_n=3, max_km=20)", (2, 3, 20.0)),
    ]:
        res_df = run_tables[cfg]
        eval_df = res_df.dropna(subset=["two_stage_pred"]).copy()
        print(f"\n--- Detailed Breakdown: {cfg_label} (evaluable n={len(eval_df):,}) ---")

        # Same-subset baseline comparison
        print("  Matched-subset baseline comparison (on evaluable rows):")
        print_breakdown_line(
            "Two-stage coordinate est.",
            calc_metrics(eval_df["actual_next"], eval_df["two_stage_pred"]),
        )
        print_breakdown_line(
            "Persistence (held-out stn)",
            calc_metrics(eval_df["actual_next"], eval_df["persistence_self"]),
        )
        print_breakdown_line(
            "Ridge self [DIAGNOSTIC ONLY]",
            calc_metrics(eval_df["actual_next"], eval_df["ridge_self_diag"]),
        )

        # Seen vs Unseen stations
        print("  By training-history status:")
        for seen_val, lbl in [(True, "Seen in train_2016_2022"), (False, "Unseen in train_2016_2022")]:
            sub = eval_df[eval_df["seen_in_train"] == seen_val]
            if len(sub) > 0:
                print_breakdown_line(lbl, calc_metrics(sub["actual_next"], sub["two_stage_pred"]))

        # By nearest-neighbor distance
        dist_bins = [0.0, 2.0, 5.0, 10.0, np.inf]
        dist_labels = ["<= 2 km", "2-5 km", "5-10 km", "> 10 km"]
        eval_df["dist_bin"] = pd.cut(
            eval_df["nearest_km"], bins=dist_bins, labels=dist_labels, include_lowest=True
        )
        print("  By nearest-neighbor distance:")
        for lbl in dist_labels:
            sub = eval_df[eval_df["dist_bin"] == lbl]
            if len(sub) > 0:
                print_breakdown_line(lbl, calc_metrics(sub["actual_next"], sub["two_stage_pred"]))

        # By neighbor count
        n_bins = [0, 4, 9, 19, np.inf]
        n_labels = ["3-4 neighbors", "5-9 neighbors", "10-19 neighbors", "20+ neighbors"]
        eval_df["n_bin"] = pd.cut(eval_df["n_neighbors"], bins=n_bins, labels=n_labels)
        print("  By neighbor count:")
        for lbl in n_labels:
            sub = eval_df[eval_df["n_bin"] == lbl]
            if len(sub) > 0:
                print_breakdown_line(lbl, calc_metrics(sub["actual_next"], sub["two_stage_pred"]))

    print("\n" + "=" * 100)
    print("TWO-STAGE SPATIAL FORECAST VALIDATION COMPLETE (test_2024 UNTOUCHED)")
    print("=" * 100)


if __name__ == "__main__":
    main()
