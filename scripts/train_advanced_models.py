"""Phase 2 — Step 2: Advanced Model Comparison script for HydroLens.

This script extends the Phase 2 baseline workflow by comparing three tree-based
ensemble regressors against Persistence and Ridge Regression (`alpha=10`):
1. Random Forest Regressor
2. Extra Trees Regressor
3. Gradient Boosting Regressor

Important safeguards:
- Follows the exact approved 10-feature set and `station_code` text loading
  from `scripts/train_baselines.py`.
- Fits strictly on `train_2016_2022` and compares models on `validation_2023`.
- Does NOT evaluate `test_2024` (kept untouched until final model selection).
- Preserves all original groundwater values (no clipping or outlier removal).
- Uses reproducible random seeds (`random_state=42`).
- Reports metrics in unverified source groundwater units (not mbgl).

Usage:
    python scripts/train_advanced_models.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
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
RANDOM_SEED = 42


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


def evaluate_split_breakdown(
    df_split: pd.DataFrame,
    y_pred: np.ndarray,
    train_stations: set[str],
) -> dict[str, dict[str, float]]:
    """Compute overall, seen-station, and unseen-station metrics."""
    seen_mask = df_split["station_code"].isin(train_stations).to_numpy()
    return {
        "overall": compute_metrics(df_split[TARGET_COL], y_pred),
        "seen": compute_metrics(df_split.loc[seen_mask, TARGET_COL], y_pred[seen_mask]),
        "unseen": compute_metrics(df_split.loc[~seen_mask, TARGET_COL], y_pred[~seen_mask]),
    }


def print_breakdown(model_label: str, breakdown: dict[str, dict[str, float]]) -> None:
    """Print overall, seen, and unseen metrics for a model."""
    for subset_key, subset_name in [
        ("overall", "Overall"),
        ("seen", "Seen stations"),
        ("unseen", "Unseen stations"),
    ]:
        m = breakdown[subset_key]
        print(
            f"  {model_label:<30} | {subset_name:<15} | n={m['n']:<5} | "
            f"MAE={m['mae']:7.4f} | RMSE={m['rmse']:7.4f} | R2={m['r2']:7.4f}"
        )


def search_model_family(
    family_name: str,
    model_cls,
    param_grid: list[dict],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
):
    """Fit each candidate config on train_2016_2022 and select best on validation_2023 RMSE."""
    print(f"\n--- {family_name} Hyperparameter Search (Validation 2023) ---")
    best_model = None
    best_params = None
    best_val_pred = None
    best_rmse = float("inf")

    for params in param_grid:
        model = model_cls(**params)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        m = compute_metrics(y_val, val_pred)
        print(
            f"  params={params} -> "
            f"MAE={m['mae']:7.4f} | RMSE={m['rmse']:7.4f} | R2={m['r2']:7.4f}"
        )
        if m["rmse"] < best_rmse:
            best_rmse = m["rmse"]
            best_model = model
            best_params = params
            best_val_pred = val_pred

    print(f"Selected {family_name} config (lowest Validation RMSE): {best_params}")
    return best_model, best_params, best_val_pred


def main() -> None:
    """Run Phase 2 Step 2 validation comparison (no test set evaluation)."""
    print("=" * 94)
    print("HYDROLENS PHASE 2 — STEP 2: ADVANCED MODEL COMPARISON (VALIDATION ONLY)")
    print("=" * 94)

    df = load_and_validate_data(DATA_PATH)
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()

    train_stations = set(train_df["station_code"].unique())
    X_train, y_train = train_df[APPROVED_FEATURES], train_df[TARGET_COL]
    X_val, y_val = val_df[APPROVED_FEATURES], val_df[TARGET_COL]

    print(
        f"Train: {len(train_df):,} rows ({len(train_stations)} stations) | "
        f"Validation: {len(val_df):,} rows ({val_df['station_code'].nunique()} stations)"
    )
    print("Note: test_2024 is intentionally NOT loaded or evaluated in this step.")

    # 1. Baseline models (from Step 1)
    val_persist_pred = val_df["groundwater_level_value"].to_numpy()

    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    ridge_pipe.fit(X_train, y_train)
    val_ridge_pred = ridge_pipe.predict(X_val)

    # 2. Small, reproducible hyperparameter grids for the 3 advanced models
    rf_grid = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 5, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 2, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5, "random_state": RANDOM_SEED, "n_jobs": -1},
    ]

    et_grid = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 5, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 2, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "random_state": RANDOM_SEED, "n_jobs": -1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5, "random_state": RANDOM_SEED, "n_jobs": -1},
    ]

    gb_grid = [
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 3, "random_state": RANDOM_SEED},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 3, "random_state": RANDOM_SEED},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 3, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
        {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 3, "min_samples_leaf": 3, "random_state": RANDOM_SEED},
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
    ]

    rf_model, rf_params, val_rf_pred = search_model_family(
        "Random Forest", RandomForestRegressor, rf_grid, X_train, y_train, X_val, y_val
    )
    et_model, et_params, val_et_pred = search_model_family(
        "Extra Trees", ExtraTreesRegressor, et_grid, X_train, y_train, X_val, y_val
    )
    gb_model, gb_params, val_gb_pred = search_model_family(
        "Gradient Boosting", GradientBoostingRegressor, gb_grid, X_train, y_train, X_val, y_val
    )

    # 3. Unified Validation Comparison Table
    print("\n" + "=" * 94)
    print("VALIDATION COMPARISON SUMMARY (2023) — OVERALL, SEEN, AND UNSEEN STATIONS")
    print("=" * 94)

    results = [
        ("Persistence", val_persist_pred),
        ("Ridge (alpha=10)", val_ridge_pred),
        ("Random Forest", val_rf_pred),
        ("Extra Trees", val_et_pred),
        ("Gradient Boosting", val_gb_pred),
    ]

    for name, pred in results:
        breakdown = evaluate_split_breakdown(val_df, pred, train_stations)
        print_breakdown(name, breakdown)
        print("-" * 94)

    # 4. Feature Importances for Selected Tree Models
    print("\nFEATURE IMPORTANCES (Selected Models):")
    for name, model in [
        ("Random Forest", rf_model),
        ("Extra Trees", et_model),
        ("Gradient Boosting", gb_model),
    ]:
        top_feats = sorted(
            zip(APPROVED_FEATURES, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )[:5]
        formatted = ", ".join(f"{f}={imp:.4f}" for f, imp in top_feats)
        print(f"  - {name:<18}: {formatted}")

    print("\n" + "=" * 94)
    print("VALIDATION COMPARISON COMPLETE (test_2024 NOT EVALUATED)")
    print("=" * 94)


if __name__ == "__main__":
    main()
