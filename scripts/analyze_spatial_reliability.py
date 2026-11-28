"""Phase 3 — Reliability Analysis of Two-Stage Spatial Forecasts (validation_2023).

Analyzes how two-stage coordinate forecast errors vary by:
1. Number of valid neighboring stations (`n_neighbors`)
2. Distance to nearest neighbor (`nearest_km`)
3. Distance to farthest neighbor used (`farthest_km`)
4. Neighbor disagreement (`neighbor_std` and `neighbor_iqr`)

Also tests whether the proposed heuristic High / Medium / Low reliability
tiers exhibit meaningfully different absolute error distributions using
non-parametric Kruskal-Wallis and Mann-Whitney U tests.

Safeguards:
- `test_2024` is dropped immediately on load and kept completely untouched.
- `Ridge(alpha=10)` is fit strictly on `train_2016_2022`.
- Reliability tiers are heuristic indicators only, NOT calibrated probabilities.
- All metrics are in unverified source groundwater units.

Usage:
    python scripts/analyze_spatial_reliability.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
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
IDW_POWER = 2
MIN_NEIGHBORS = 3
EARTH_RADIUS_KM = 6371.0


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
    """Load CSV with station_code as text and keep only train_2016_2022 and validation_2023."""
    if not path.exists():
        print(f"ERROR: Dataset not found at {path.resolve()}")
        sys.exit(1)

    df = pd.read_csv(path, dtype={"station_code": str})
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}")
        sys.exit(1)

    # Drop test_2024 immediately so it remains completely untouched
    train_df = df[df["temporal_split"] == "train_2016_2022"].copy()
    val_df = df[df["temporal_split"] == "validation_2023"].copy()
    return train_df, val_df


def assign_reliability_tier(row: pd.Series) -> str:
    """Assign heuristic reliability tier (not a calibrated probability)."""
    if pd.isna(row["two_stage_pred"]) or row["n_neighbors"] < MIN_NEIGHBORS:
        return "Insufficient Data"
    if row["nearest_km"] > 6.0 or row["farthest_km"] > 10.0 or row["neighbor_std"] > 30.0:
        return "Low"
    if (
        row["n_neighbors"] >= 5
        and row["nearest_km"] <= 3.0
        and row["farthest_km"] <= 10.0
        and row["neighbor_std"] <= 15.0
    ):
        return "High"
    return "Medium"


def build_two_stage_table(val_df: pd.DataFrame, max_distance_km: float) -> pd.DataFrame:
    """Run two-stage LOSO IDW on validation_2023 and record neighbor diagnostics."""
    records = []

    for ym, grp in val_df.groupby("year_month", sort=True):
        stations = grp["station_code"].to_numpy()
        lats = grp["latitude"].to_numpy()
        lons = grp["longitude"].to_numpy()
        actual_next = grp[TARGET_COL].to_numpy()
        ridge_self = grp["ridge_pred"].to_numpy()

        dist_mat = haversine_matrix_km(lats, lons)

        for i in range(len(grp)):
            other_mask = stations != stations[i]
            dists = dist_mat[i, other_mask]
            neighbor_forecasts = ridge_self[other_mask]

            within = dists <= max_distance_km
            valid_dists = dists[within]
            valid_forecasts = neighbor_forecasts[within]
            n_neighbors = int(len(valid_forecasts))

            if n_neighbors < MIN_NEIGHBORS:
                records.append(
                    {
                        "forecast_origin": ym,
                        "station_code": stations[i],
                        "actual_next": float(actual_next[i]),
                        "two_stage_pred": np.nan,
                        "abs_error": np.nan,
                        "n_neighbors": n_neighbors,
                        "nearest_km": float(valid_dists.min()) if n_neighbors > 0 else np.nan,
                        "farthest_km": float(valid_dists.max()) if n_neighbors > 0 else np.nan,
                        "neighbor_std": np.nan,
                        "neighbor_iqr": np.nan,
                    }
                )
                continue

            safe_dists = np.maximum(valid_dists, 1e-6)
            weights = 1.0 / (safe_dists ** IDW_POWER)
            pred = float(np.sum(weights * valid_forecasts) / np.sum(weights))
            q75, q25 = np.percentile(valid_forecasts, [75, 25])

            records.append(
                {
                    "forecast_origin": ym,
                    "station_code": stations[i],
                    "actual_next": float(actual_next[i]),
                    "two_stage_pred": pred,
                    "abs_error": abs(float(actual_next[i]) - pred),
                    "n_neighbors": n_neighbors,
                    "nearest_km": float(valid_dists.min()),
                    "farthest_km": float(valid_dists.max()),
                    "neighbor_std": float(np.std(valid_forecasts, ddof=1)),
                    "neighbor_iqr": float(q75 - q25),
                }
            )

    out = pd.DataFrame(records)
    out["reliability_tier"] = out.apply(assign_reliability_tier, axis=1)
    return out


def summarize_group(df_sub: pd.DataFrame, label: str) -> None:
    """Print error distribution summary for a group."""
    if len(df_sub) == 0:
        print(f"  {label:<24} | n=    0")
        return
    mae = mean_absolute_error(df_sub["actual_next"], df_sub["two_stage_pred"])
    rmse = root_mean_squared_error(df_sub["actual_next"], df_sub["two_stage_pred"])
    medae = median_absolute_error(df_sub["actual_next"], df_sub["two_stage_pred"])
    p75 = float(df_sub["abs_error"].quantile(0.75))
    p90 = float(df_sub["abs_error"].quantile(0.90))
    r2 = r2_score(df_sub["actual_next"], df_sub["two_stage_pred"]) if len(df_sub) >= 2 else np.nan
    print(
        f"  {label:<24} | n={len(df_sub):>5,} | MAE={mae:6.2f} | MedAE={medae:6.2f} | "
        f"P75={p75:6.2f} | P90={p90:6.2f} | RMSE={rmse:6.2f} | R2={r2:6.3f}"
    )


def analyze_dimension(eval_df: pd.DataFrame, col: str, bins: list, labels: list[str], title: str) -> None:
    """Print binned error metrics and Spearman correlation for one spatial diagnostic."""
    print(f"\n--- Error by {title} ---")
    binned = pd.cut(eval_df[col], bins=bins, labels=labels, include_lowest=True)
    for lbl in labels:
        summarize_group(eval_df[binned == lbl], lbl)
    rho, pval = spearmanr(eval_df[col], eval_df["abs_error"])
    print(f"  Spearman corr({col}, abs_error): rho={rho:+.4f}, p={pval:.4e}")


def test_reliability_tiers(res_df: pd.DataFrame, title: str) -> None:
    """Evaluate High/Medium/Low error distributions and run non-parametric tests."""
    print("\n" + "=" * 96)
    print(f"RELIABILITY TIER ANALYSIS — {title}")
    print("=" * 96)
    eval_df = res_df.dropna(subset=["two_stage_pred"]).copy()
    insuff_n = int((res_df["reliability_tier"] == "Insufficient Data").sum())
    print(f"Total rows: {len(res_df):,} | Evaluable: {len(eval_df):,} | Insufficient Data: {insuff_n:,}")

    tier_groups = {}
    for tier in ["High", "Medium", "Low"]:
        sub = eval_df[eval_df["reliability_tier"] == tier]
        tier_groups[tier] = sub
        summarize_group(sub, f"Tier: {tier}")

    # Kruskal-Wallis test across non-empty tiers
    arrays = [g["abs_error"].to_numpy() for g in tier_groups.values() if len(g) > 0]
    if len(arrays) >= 2:
        h_stat, kw_p = kruskal(*arrays)
        print(f"\n  Kruskal-Wallis test on |error| across tiers: H={h_stat:.4f}, p={kw_p:.4e}")

    # Pairwise Mann-Whitney U tests
    for t1, t2 in [("High", "Medium"), ("Medium", "Low"), ("High", "Low")]:
        g1, g2 = tier_groups[t1]["abs_error"], tier_groups[t2]["abs_error"]
        if len(g1) > 0 and len(g2) > 0:
            u_stat, u_p = mannwhitneyu(g1, g2, alternative="two-sided")
            print(f"  Mann-Whitney U ({t1} vs {t2}): U={u_stat:,.1f}, p={u_p:.4e}")


def main() -> None:
    """Run Phase 3 reliability analysis on validation_2023 (test_2024 untouched)."""
    print("=" * 96)
    print("HYDROLENS PHASE 3 — SPATIAL RELIABILITY ANALYSIS (validation_2023, test_2024 UNTOUCHED)")
    print("=" * 96)

    train_df, val_df = load_train_and_val(DATA_PATH)
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=FIXED_RIDGE_ALPHA))])
    ridge_pipe.fit(train_df[APPROVED_FEATURES], train_df[TARGET_COL])
    val_df["ridge_pred"] = ridge_pipe.predict(val_df[APPROVED_FEATURES])

    # Primary 10 km analysis
    res_10 = build_two_stage_table(val_df, max_distance_km=10.0)
    eval_10 = res_10.dropna(subset=["two_stage_pred"]).copy()

    print("\n--- DETAILED SPATIAL DIAGNOSTICS (Primary: power=2, min_n=3, max_km=10) ---")
    analyze_dimension(
        eval_10,
        "n_neighbors",
        [0, 4, 9, 19, np.inf],
        ["3-4 neighbors", "5-9 neighbors", "10-19 neighbors", "20+ neighbors"],
        "Neighbor Count",
    )
    analyze_dimension(
        eval_10,
        "nearest_km",
        [0.0, 2.0, 5.0, 10.0],
        ["<= 2 km", "2-5 km", "5-10 km"],
        "Nearest Neighbor Distance",
    )
    analyze_dimension(
        eval_10,
        "farthest_km",
        [0.0, 5.0, 8.0, 10.0],
        ["<= 5 km", "5-8 km", "8-10 km"],
        "Farthest Neighbor Distance",
    )
    analyze_dimension(
        eval_10,
        "neighbor_std",
        [-0.01, 15.0, 30.0, 50.0, np.inf],
        ["Std <= 15", "Std 15-30", "Std 30-50", "Std > 50"],
        "Neighbor Disagreement (neighbor_std)",
    )

    test_reliability_tiers(res_10, "Primary 10 km Radius")

    # Fallback 20 km analysis
    res_20 = build_two_stage_table(val_df, max_distance_km=20.0)
    test_reliability_tiers(res_20, "Fallback 20 km Radius")

    print("\n" + "=" * 96)
    print("RELIABILITY ANALYSIS COMPLETE (test_2024 UNTOUCHED)")
    print("=" * 96)


if __name__ == "__main__":
    main()
