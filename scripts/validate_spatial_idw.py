"""Phase 3 — Step 1: Leave-One-Station-Out (LOSO) Spatial IDW Validation.

This script validates an Inverse-Distance Weighting (IDW) spatial estimator
using Leave-One-Station-Out cross-validation per calendar month (`year_month`).

Data note:
- In this workspace, `14_station_location_inventory.csv`,
  `06_combined_observed_station_month.csv`, and
  `07_station_month_calendar_panel.csv` are not present under `data/preprocessed/`.
- Accordingly, this script uses the observed station-month records in
  `data/preprocessed/11_model_ready_train_validation_test.csv`
  (`station_code`, `latitude`, `longitude`, `year_month`,
  `groundwater_level_value`, `temporal_split`).

Leakage & split safeguards:
- `station_code` is read as text (`str`).
- Coordinates (`latitude`, `longitude`) are used ONLY to compute Haversine
  distances in kilometres.
- For each target station-month, the target `station_code` is completely
  excluded from the neighbor set, and only same-month (`year_month`)
  observations are used (no future observations).
- `test_2024` is dropped immediately and kept completely untouched.
- Results are reported separately for `train_2016_2022` and `validation_2023`.

Usage:
    python scripts/validate_spatial_idw.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)


DATA_PATH = Path("data/preprocessed/11_model_ready_train_validation_test.csv")
EARTH_RADIUS_KM = 6371.0

IDW_POWERS = [1, 2]
MIN_NEIGHBORS_LIST = [3, 5]
MAX_DISTANCES_KM = [5.0, 10.0, 20.0]


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (km) for arrays of lat/lon."""
    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_observed_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CSV, verify columns, and return train_2016_2022 and validation_2023 only."""
    if not path.exists():
        print(f"ERROR: Dataset not found at {path.resolve()}")
        sys.exit(1)

    df = pd.read_csv(path, dtype={"station_code": str})
    required = [
        "station_code",
        "latitude",
        "longitude",
        "year_month",
        "groundwater_level_value",
        "temporal_split",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}")
        sys.exit(1)

    # Keep test_2024 completely untouched by dropping it immediately
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()

    # Ensure valid finite observations
    train_df = train_df.dropna(subset=["latitude", "longitude", "groundwater_level_value"])
    val_df = val_df.dropna(subset=["latitude", "longitude", "groundwater_level_value"])
    return train_df, val_df


def run_loso_idw(
    df_split: pd.DataFrame,
    power: int,
    min_neighbors: int,
    max_distance_km: float,
) -> pd.DataFrame:
    """Run Leave-One-Station-Out IDW per calendar month for a given configuration."""
    records = []

    for ym, grp in df_split.groupby("year_month", sort=True):
        stations = grp["station_code"].to_numpy()
        lats = grp["latitude"].to_numpy()
        lons = grp["longitude"].to_numpy()
        vals = grp["groundwater_level_value"].to_numpy()

        dist_mat = haversine_matrix_km(lats, lons)

        for i in range(len(grp)):
            # Exclude the target station completely from the neighbor set
            other_mask = stations != stations[i]
            dists = dist_mat[i, other_mask]
            neighbor_vals = vals[other_mask]

            within_mask = dists <= max_distance_km
            valid_dists = dists[within_mask]
            valid_vals = neighbor_vals[within_mask]

            n_neighbors = int(len(valid_vals))
            if n_neighbors < min_neighbors:
                records.append(
                    {
                        "year_month": ym,
                        "station_code": stations[i],
                        "actual": float(vals[i]),
                        "pred": np.nan,
                        "n_neighbors": n_neighbors,
                        "nearest_km": float(valid_dists.min()) if n_neighbors > 0 else np.nan,
                        "farthest_km": float(valid_dists.max()) if n_neighbors > 0 else np.nan,
                        "neighbor_std": np.nan,
                    }
                )
                continue

            # Guard against exact 0-km distance if two distinct station_codes overlap
            safe_dists = np.maximum(valid_dists, 1e-6)
            weights = 1.0 / (safe_dists ** power)
            pred = float(np.sum(weights * valid_vals) / np.sum(weights))

            records.append(
                {
                    "year_month": ym,
                    "station_code": stations[i],
                    "actual": float(vals[i]),
                    "pred": pred,
                    "n_neighbors": n_neighbors,
                    "nearest_km": float(valid_dists.min()),
                    "farthest_km": float(valid_dists.max()),
                    "neighbor_std": float(np.std(valid_vals, ddof=1)) if n_neighbors > 1 else 0.0,
                }
            )

    return pd.DataFrame(records)


def summarize_metrics(res_df: pd.DataFrame) -> dict[str, float]:
    """Compute coverage, MAE, RMSE, MedAE, and R^2 for a LOSO result table."""
    total_n = len(res_df)
    eval_df = res_df.dropna(subset=["pred"])
    eval_n = len(eval_df)
    coverage_pct = 100.0 * eval_n / total_n if total_n > 0 else 0.0

    if eval_n == 0:
        return {
            "total_n": total_n,
            "eval_n": 0,
            "coverage_pct": 0.0,
            "insufficient_pct": 100.0,
            "mae": np.nan,
            "rmse": np.nan,
            "medae": np.nan,
            "r2": np.nan,
        }

    y_true = eval_df["actual"]
    y_pred = eval_df["pred"]
    return {
        "total_n": total_n,
        "eval_n": eval_n,
        "coverage_pct": coverage_pct,
        "insufficient_pct": 100.0 - coverage_pct,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def print_grid_results(split_label: str, df_split: pd.DataFrame) -> dict[tuple, pd.DataFrame]:
    """Evaluate all 12 IDW configurations on a split and print summary table."""
    print("\n" + "=" * 102)
    print(f"LOSO SPATIAL IDW VALIDATION — {split_label} (total rows={len(df_split):,})")
    print("=" * 102)
    print(
        f"  {'Power':>5} | {'MinN':>4} | {'MaxKm':>5} | {'Evaluable':>15} | "
        f"{'Cov%':>6} | {'Insuff%':>7} | {'MAE':>7} | {'RMSE':>7} | {'MedAE':>7} | {'R2':>7}"
    )
    print("-" * 102)

    all_runs = {}
    for p in IDW_POWERS:
        for min_n in MIN_NEIGHBORS_LIST:
            for max_km in MAX_DISTANCES_KM:
                res_df = run_loso_idw(df_split, p, min_n, max_km)
                all_runs[(p, min_n, max_km)] = res_df
                m = summarize_metrics(res_df)
                print(
                    f"  {p:>5} | {min_n:>4} | {max_km:>5.0f} | "
                    f"{m['eval_n']:>6,}/{m['total_n']:<8,} | "
                    f"{m['coverage_pct']:>5.1f}% | {m['insufficient_pct']:>6.1f}% | "
                    f"{m['mae']:>7.3f} | {m['rmse']:>7.3f} | {m['medae']:>7.3f} | {m['r2']:>7.3f}"
                )
    return all_runs


def print_stratified_breakdown(res_df: pd.DataFrame, config_label: str) -> None:
    """Print performance by nearest-neighbor distance and neighbor count."""
    eval_df = res_df.dropna(subset=["pred"]).copy()
    print(f"\n--- Stratified Breakdown for {config_label} (n={len(eval_df):,}) ---")

    # 1. By distance to nearest neighbor
    dist_bins = [0.0, 2.0, 5.0, 10.0, np.inf]
    dist_labels = ["<= 2 km", "2-5 km", "5-10 km", "> 10 km"]
    eval_df["dist_bin"] = pd.cut(
        eval_df["nearest_km"], bins=dist_bins, labels=dist_labels, include_lowest=True
    )
    print("  By distance to nearest neighbor:")
    for lbl in dist_labels:
        sub = eval_df[eval_df["dist_bin"] == lbl]
        if len(sub) > 0:
            mae = mean_absolute_error(sub["actual"], sub["pred"])
            rmse = root_mean_squared_error(sub["actual"], sub["pred"])
            medae = median_absolute_error(sub["actual"], sub["pred"])
            r2 = r2_score(sub["actual"], sub["pred"]) if len(sub) >= 2 else np.nan
            print(
                f"    {lbl:<10}: n={len(sub):>5,} | MAE={mae:7.3f} | "
                f"RMSE={rmse:7.3f} | MedAE={medae:7.3f} | R2={r2:7.3f}"
            )

    # 2. By number of available neighbors (sparse vs dense)
    n_bins = [0, 4, 9, 19, np.inf]
    n_labels = ["3-4 neighbors", "5-9 neighbors", "10-19 neighbors", "20+ neighbors"]
    eval_df["n_bin"] = pd.cut(eval_df["n_neighbors"], bins=n_bins, labels=n_labels)
    print("  By number of available neighbors (sparse -> dense):")
    for lbl in n_labels:
        sub = eval_df[eval_df["n_bin"] == lbl]
        if len(sub) > 0:
            mae = mean_absolute_error(sub["actual"], sub["pred"])
            rmse = root_mean_squared_error(sub["actual"], sub["pred"])
            medae = median_absolute_error(sub["actual"], sub["pred"])
            r2 = r2_score(sub["actual"], sub["pred"]) if len(sub) >= 2 else np.nan
            print(
                f"    {lbl:<16}: n={len(sub):>5,} | MAE={mae:7.3f} | "
                f"RMSE={rmse:7.3f} | MedAE={medae:7.3f} | R2={r2:7.3f}"
            )


def main() -> None:
    """Run LOSO spatial IDW validation on 2016-2022 and 2023 (2024 untouched)."""
    print("=" * 102)
    print("HYDROLENS PHASE 3 — STEP 1: SPATIAL IDW VALIDATION (test_2024 UNTOUCHED)")
    print("=" * 102)

    train_df, val_df = load_observed_data(DATA_PATH)
    print(f"Loaded train_2016_2022: {len(train_df):,} rows ({train_df['station_code'].nunique()} stations)")
    print(f"Loaded validation_2023: {len(val_df):,} rows ({val_df['station_code'].nunique()} stations)")

    train_runs = print_grid_results("train_2016_2022", train_df)
    val_runs = print_grid_results("validation_2023", val_df)

    # Stratified breakdowns for key candidate configurations (e.g., p=2, min_n=3, max_km=10 & 20)
    for cfg in [(2, 3, 10.0), (2, 3, 20.0), (1, 3, 10.0)]:
        p, mn, mk = cfg
        print_stratified_breakdown(
            train_runs[cfg], f"train_2016_2022 (power={p}, min_n={mn}, max_km={mk:.0f})"
        )
        print_stratified_breakdown(
            val_runs[cfg], f"validation_2023 (power={p}, min_n={mn}, max_km={mk:.0f})"
        )

    print("\n" + "=" * 102)
    print("SPATIAL IDW VALIDATION COMPLETE")
    print("=" * 102)


if __name__ == "__main__":
    main()
