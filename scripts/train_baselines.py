"""Phase 2 Baseline Forecasting script for HydroLens.

This script builds and evaluates three baseline forecasting models on the
chronological splits defined in `MODEL_FEATURES_AND_SPLIT_GUIDE.md`:
1. Persistence: predicts next month's groundwater level as the current month's value.
2. Seasonal Naive: predicts next month's groundwater level using the same station's
   groundwater value from 12 months earlier (evaluated only where that prior value
   is available and valid).
3. Ridge Regression: linear regression with L2 regularization and feature scaling,
   fit strictly on the training split (`train_2016_2022`).

Important safeguards:
- `station_code` is read as text (`str`) to preserve identifier formatting.
- Only the 10 approved predictor features are used; no IDs, coordinates,
  split labels, QA flags, or target-derived metadata are used as predictors.
- All original values (including negative and extreme values) are preserved.
- Model selection / Ridge alpha comparison uses `validation_2023` only;
  `test_2024` is evaluated once after model choices are fixed.
- Metrics are reported in unverified "source groundwater units" (not mbgl).

Usage:
    python scripts/train_baselines.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/preprocessed/11_model_ready_train_validation_test.csv")

TARGET_COL = "target_next_month_groundwater_level_value"

# Approved predictor features from MODEL_FEATURES_AND_SPLIT_GUIDE.md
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

REQUIRED_META_COLS = [
    "station_code",
    "month_start",
    "target_month",
    "temporal_split",
]

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def load_and_validate_data(path: Path) -> pd.DataFrame:
    """Load CSV with station_code as text and verify all required columns exist."""
    if not path.exists():
        print(f"ERROR: Dataset not found at {path.resolve()}")
        sys.exit(1)

    # Read station_code explicitly as text per DATA_DICTIONARY.md
    df = pd.read_csv(path, dtype={"station_code": str})

    required_cols = REQUIRED_META_COLS + [TARGET_COL] + APPROVED_FEATURES
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing required columns in dataset: {missing_cols}")
        sys.exit(1)

    # Parse dates for chronological checks and seasonal-naive 12-month lookup
    df["month_start_dt"] = pd.to_datetime(df["month_start"], errors="raise")
    df["target_month_dt"] = pd.to_datetime(df["target_month"], errors="raise")

    # Verify no missing values in target or approved predictors
    null_counts = df[[TARGET_COL] + APPROVED_FEATURES].isna().sum()
    if (null_counts > 0).any():
        print("ERROR: Unexpected missing values in target or approved features:")
        print(null_counts[null_counts > 0])
        sys.exit(1)

    return df


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 in source groundwater units."""
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_seasonal_naive_predictions(df: pd.DataFrame) -> pd.Series:
    """Look up each station's groundwater value 12 months before `target_month`.

    For a row predicting `target_month` (e.g., 2023-06-01), the seasonal naive
    forecast is that same station's observed groundwater level in `2022-06-01`.
    We build the station-month lookup from observed `month_start` values and
    observed `target_month` values (which represent `groundwater_level_value`
    at that calendar month), then match `(station_code, target_month - 12 months)`.
    Because `target_month - 12 months` is always 11 months before `month_start`,
    this lookup uses only past observations.
    """
    obs_current = df[["station_code", "month_start_dt", "groundwater_level_value"]].rename(
        columns={"month_start_dt": "obs_month", "groundwater_level_value": "obs_value"}
    )
    obs_target = df[["station_code", "target_month_dt", TARGET_COL]].rename(
        columns={"target_month_dt": "obs_month", TARGET_COL: "obs_value"}
    )

    # Combine and deduplicate; both sources represent the same station-month value
    obs_lookup = (
        pd.concat([obs_current, obs_target], ignore_index=True)
        .dropna(subset=["obs_value"])
        .drop_duplicates(subset=["station_code", "obs_month"])
    )

    lookup_keys = pd.DataFrame(
        {
            "station_code": df["station_code"],
            "obs_month": df["target_month_dt"] - pd.DateOffset(months=12),
        }
    )
    merged = lookup_keys.merge(obs_lookup, on=["station_code", "obs_month"], how="left")
    return pd.Series(merged["obs_value"].to_numpy(), index=df.index, name="seasonal_naive_pred")


def print_metric_row(label: str, metrics: dict[str, float], total_n: int | None = None) -> None:
    """Print a formatted metrics summary line."""
    n_str = f"{metrics['n']:,}"
    if total_n is not None and total_n > 0:
        pct = 100.0 * metrics["n"] / total_n
        n_str = f"{metrics['n']:,}/{total_n:,} ({pct:5.1f}%)"
    print(
        f"  {label:<28} | n={n_str:<18} | "
        f"MAE={metrics['mae']:7.4f} | RMSE={metrics['rmse']:7.4f} | R2={metrics['r2']:7.4f}"
    )


def evaluate_by_station_history(
    df_split: pd.DataFrame,
    y_pred: np.ndarray,
    train_stations: set[str],
    model_name: str,
) -> None:
    """Print overall, seen-in-training, and unseen-in-training metrics for a split."""
    valid_mask = np.isfinite(y_pred)
    seen_mask = df_split["station_code"].isin(train_stations).to_numpy()

    total_n = len(df_split)
    overall_m = compute_metrics(df_split.loc[valid_mask, TARGET_COL], y_pred[valid_mask])
    print_metric_row(f"{model_name} [Overall]", overall_m, total_n if not valid_mask.all() else None)

    seen_valid = valid_mask & seen_mask
    if seen_valid.any():
        seen_total = int(seen_mask.sum())
        seen_m = compute_metrics(df_split.loc[seen_valid, TARGET_COL], y_pred[seen_valid])
        print_metric_row(
            f"{model_name} [Seen stations]",
            seen_m,
            seen_total if seen_valid.sum() < seen_total else None,
        )

    unseen_valid = valid_mask & (~seen_mask)
    unseen_total = int((~seen_mask).sum())
    if unseen_total > 0:
        if unseen_valid.any():
            unseen_m = compute_metrics(df_split.loc[unseen_valid, TARGET_COL], y_pred[unseen_valid])
            print_metric_row(
                f"{model_name} [Unseen stations]",
                unseen_m,
                unseen_total if unseen_valid.sum() < unseen_total else None,
            )
        else:
            print(
                f"  {model_name + ' [Unseen stations]':<28} | "
                f"n=0/{unseen_total:,} (  0.0%) | No valid 12-month prior observations"
            )


def main() -> None:
    """Run Phase 2 baseline training and evaluation."""
    print("=" * 88)
    print("HYDROLENS PHASE 2: BASELINE FORECASTING")
    print("=" * 88)

    df = load_and_validate_data(DATA_PATH)
    print(f"Loaded {len(df):,} rows from {DATA_PATH}")
    print(f"Target: {TARGET_COL} (source groundwater units; datum unverified)")
    print(f"Approved predictors ({len(APPROVED_FEATURES)}): {', '.join(APPROVED_FEATURES)}")

    # Split chronologically using temporal_split
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()
    test_df = df[df["temporal_split"] == "test_2024"].copy()

    train_stations = set(train_df["station_code"].unique())
    print(
        f"\nSplit sizes -> Train: {len(train_df):,} ({len(train_stations)} stations) | "
        f"Validation: {len(val_df):,} ({val_df['station_code'].nunique()} stations) | "
        f"Test: {len(test_df):,} ({test_df['station_code'].nunique()} stations)"
    )

    # Precompute Seasonal Naive predictions across the dataset (strictly 12m prior)
    df["seasonal_naive_pred"] = build_seasonal_naive_predictions(df)
    train_sn = df.loc[train_df.index, "seasonal_naive_pred"].to_numpy()
    val_sn = df.loc[val_df.index, "seasonal_naive_pred"].to_numpy()
    test_sn = df.loc[test_df.index, "seasonal_naive_pred"].to_numpy()

    # 1. Select Ridge alpha using ONLY train_2016_2022 fit and validation_2023 evaluation
    print("\n" + "-" * 88)
    print("RIDGE REGRESSION ALPHA COMPARISON (Fit on Train 2016-2022, Evaluate on Validation 2023)")
    print("-" * 88)
    X_train = train_df[APPROVED_FEATURES]
    y_train = train_df[TARGET_COL]
    X_val = val_df[APPROVED_FEATURES]
    y_val = val_df[TARGET_COL]
    X_test = test_df[APPROVED_FEATURES]

    best_alpha = None
    best_val_rmse = float("inf")
    best_ridge_pipeline = None

    for alpha in RIDGE_ALPHAS:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        m = compute_metrics(y_val, val_pred)
        print_metric_row(f"Ridge (alpha={alpha:g})", m)
        if m["rmse"] < best_val_rmse:
            best_val_rmse = m["rmse"]
            best_alpha = alpha
            best_ridge_pipeline = pipe

    print(f"\nSelected Ridge alpha based on lowest Validation RMSE: alpha={best_alpha:g}")

    # Inspect standardized Ridge coefficients for interpretability
    ridge_step = best_ridge_pipeline.named_steps["ridge"]
    print(f"\nRidge (alpha={best_alpha:g}) intercept: {ridge_step.intercept_:.4f}")
    print("Standardized coefficients (per 1 SD change in feature):")
    for feat, coef in sorted(
        zip(APPROVED_FEATURES, ridge_step.coef_), key=lambda x: abs(x[1]), reverse=True
    ):
        print(f"  - {feat:<32}: {coef:+.4f}")

    # 2. Report Validation Results (Model Comparison)
    print("\n" + "-" * 88)
    print("VALIDATION SPLIT RESULTS (2023) — Used for Model Comparison")
    print("-" * 88)
    val_persist = val_df["groundwater_level_value"].to_numpy()
    val_ridge = best_ridge_pipeline.predict(X_val)
    evaluate_by_station_history(val_df, val_persist, train_stations, "Persistence")
    evaluate_by_station_history(val_df, val_sn, train_stations, "Seasonal Naive")
    evaluate_by_station_history(val_df, val_ridge, train_stations, f"Ridge (alpha={best_alpha:g})")

    # Also print Train fit diagnostics for reference
    print("\n" + "-" * 88)
    print("TRAINING SPLIT REFERENCE (2016-2022) — In-sample Fit Check")
    print("-" * 88)
    train_persist = train_df["groundwater_level_value"].to_numpy()
    train_ridge = best_ridge_pipeline.predict(X_train)
    print_metric_row("Persistence [Train]", compute_metrics(y_train, train_persist))
    sn_train_valid = np.isfinite(train_sn)
    print_metric_row(
        "Seasonal Naive [Train]",
        compute_metrics(y_train[sn_train_valid], train_sn[sn_train_valid]),
        len(train_df),
    )
    print_metric_row(f"Ridge (alpha={best_alpha:g}) [Train]", compute_metrics(y_train, train_ridge))

    # 3. Final Held-Out Test Evaluation (Evaluated ONCE after model choices are fixed)
    print("\n" + "-" * 88)
    print("TEST SPLIT RESULTS (2024) — Held-Out Final Evaluation")
    print("-" * 88)
    test_persist = test_df["groundwater_level_value"].to_numpy()
    test_ridge = best_ridge_pipeline.predict(X_test)
    evaluate_by_station_history(test_df, test_persist, train_stations, "Persistence")
    evaluate_by_station_history(test_df, test_sn, train_stations, "Seasonal Naive")
    evaluate_by_station_history(test_df, test_ridge, train_stations, f"Ridge (alpha={best_alpha:g})")

    print("\n" + "=" * 88)
    print("PHASE 2 BASELINE EVALUATION COMPLETE")
    print("=" * 88)


if __name__ == "__main__":
    main()
