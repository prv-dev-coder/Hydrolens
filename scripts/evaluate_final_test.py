"""Phase 2 — Step 3: Final Held-Out Test Evaluation script for HydroLens.

This script performs the final, locked evaluation on the held-out `test_2024`
split using the model choice fixed during validation:
- Primary model: Ridge Regression (alpha=10) with StandardScaler
- Benchmark: Persistence (predict next month = current month's groundwater value)

Important safeguards:
- `station_code` is read as text (`str`) to match DATA_DICTIONARY.md.
- Ridge (alpha=10) is fit strictly on `train_2016_2022` using the 10 approved
  predictors from MODEL_FEATURES_AND_SPLIT_GUIDE.md.
- `test_2024` is NOT used for tuning, feature selection, or model selection.
- All original groundwater values (including negative and extreme values) are preserved.
- Metrics are reported in unverified source groundwater units (not mbgl).

Usage:
    python scripts/evaluate_final_test.py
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

REQUIRED_META_COLS = ["station_code", "month_start", "target_month", "temporal_split"]
FIXED_RIDGE_ALPHA = 10.0


def load_and_validate_data(path: Path) -> pd.DataFrame:
    """Load CSV with station_code as text and verify required columns."""
    if not path.exists():
        print(f"ERROR: Dataset not found at {path.resolve()}")
        sys.exit(1)

    df = pd.read_csv(path, dtype={"station_code": str})
    required_cols = REQUIRED_META_COLS + [TARGET_COL] + APPROVED_FEATURES
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing required columns: {missing_cols}")
        sys.exit(1)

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


def evaluate_split(
    df_split: pd.DataFrame,
    y_pred: np.ndarray,
    train_stations: set[str],
    model_name: str,
) -> dict[str, dict[str, float]]:
    """Compute and print overall, seen-station, and unseen-station metrics."""
    valid_mask = np.isfinite(y_pred)
    seen_mask = df_split["station_code"].isin(train_stations).to_numpy()

    subsets = {
        "overall": (valid_mask, len(df_split)),
        "seen": (valid_mask & seen_mask, int(seen_mask.sum())),
        "unseen": (valid_mask & (~seen_mask), int((~seen_mask).sum())),
    }

    results = {}
    for key, (mask, total_rows) in subsets.items():
        m = compute_metrics(df_split.loc[mask, TARGET_COL], y_pred[mask])
        results[key] = m
        label = {"overall": "Overall", "seen": "Seen stations", "unseen": "Unseen stations"}[key]
        print(
            f"  {model_name:<18} | {label:<15} | "
            f"evaluable={m['n']:,}/{total_rows:,} | "
            f"MAE={m['mae']:7.4f} | RMSE={m['rmse']:7.4f} | R2={m['r2']:7.4f}"
        )
    return results


def main() -> None:
    """Fit Ridge(alpha=10) on train_2016_2022 and evaluate on held-out test_2024."""
    print("=" * 92)
    print("HYDROLENS PHASE 2 — STEP 3: FINAL HELD-OUT TEST EVALUATION (test_2024)")
    print("=" * 92)

    df = load_and_validate_data(DATA_PATH)
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()
    test_df = df[df["temporal_split"] == "test_2024"].copy()

    train_stations = set(train_df["station_code"].unique())
    print(f"Train split (2016-2022): {len(train_df):,} rows ({len(train_stations)} stations)")
    print(
        f"Test split  (2024)     : {len(test_df):,} rows "
        f"({test_df['station_code'].nunique()} stations)"
    )

    # Fit locked primary model strictly on train_2016_2022
    X_train, y_train = train_df[APPROVED_FEATURES], train_df[TARGET_COL]
    X_val = val_df[APPROVED_FEATURES]
    X_test = test_df[APPROVED_FEATURES]

    ridge_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=FIXED_RIDGE_ALPHA)),
        ]
    )
    ridge_pipeline.fit(X_train, y_train)

    # Predictions
    val_persist_pred = val_df["groundwater_level_value"].to_numpy()
    val_ridge_pred = ridge_pipeline.predict(X_val)
    test_persist_pred = test_df["groundwater_level_value"].to_numpy()
    test_ridge_pred = ridge_pipeline.predict(X_test)

    print("\n" + "-" * 92)
    print("FINAL TEST RESULTS (test_2024) — Source Groundwater Units")
    print("-" * 92)
    test_persist_res = evaluate_split(test_df, test_persist_pred, train_stations, "Persistence")
    print("-" * 92)
    test_ridge_res = evaluate_split(test_df, test_ridge_pred, train_stations, "Ridge (alpha=10)")

    print("\n" + "-" * 92)
    print("VALIDATION REFERENCE (validation_2023) — Prior Model Selection Benchmark")
    print("-" * 92)
    evaluate_split(val_df, val_persist_pred, train_stations, "Persistence")
    print("-" * 92)
    evaluate_split(val_df, val_ridge_pred, train_stations, "Ridge (alpha=10)")

    # Direct comparison: Ridge vs Persistence on Test 2024
    mae_diff = test_ridge_res["overall"]["mae"] - test_persist_res["overall"]["mae"]
    rmse_diff = test_ridge_res["overall"]["rmse"] - test_persist_res["overall"]["rmse"]
    r2_diff = test_ridge_res["overall"]["r2"] - test_persist_res["overall"]["r2"]

    print("\n" + "-" * 92)
    print("RIDGE (alpha=10) VS PERSISTENCE ON test_2024 (Overall):")
    print(f"  Delta MAE  : {mae_diff:+.4f} ({'Ridge better' if mae_diff < 0 else 'Persistence better'})")
    print(f"  Delta RMSE : {rmse_diff:+.4f} ({'Ridge better' if rmse_diff < 0 else 'Persistence better'})")
    print(f"  Delta R^2  : {r2_diff:+.4f} ({'Ridge better' if r2_diff > 0 else 'Persistence better'})")
    print("=" * 92)


if __name__ == "__main__":
    main()
