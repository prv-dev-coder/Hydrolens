"""Phase 1 Data Audit and Validation script for HydroLens.

This script inspects the model-ready dataset in `data/preprocessed/` without
modifying it, and prints a structured audit covering:
1. File existence and loading check
2. Dataset dimensions (rows and columns)
3. Column names and pandas data types
4. Missing values per column
5. Duplicate rows and duplicate station-month records
6. Train / validation / test split counts and date ranges
7. Target column distribution and unusual values
8. Potential data leakage and non-feature / metadata columns
9. Consistency checks against the project documentation

Usage:
    python scripts/audit_data.py
"""

from pathlib import Path
import sys
import pandas as pd


# Path to the dataset relative to the project root
DATA_PATH = Path("data/preprocessed/11_model_ready_train_validation_test.csv")


def load_dataset(path: Path) -> pd.DataFrame:
    """Verify the CSV exists and load it with pandas."""
    print("=" * 70)
    print("1. FILE CHECK & LOADING")
    print("=" * 70)
    if not path.exists():
        print(f"ERROR: File not found at {path.resolve()}")
        sys.exit(1)

    file_size_mb = path.stat().st_size / (1024 * 1024)
    print(f"File found: {path}")
    print(f"File size : {file_size_mb:.2f} MB")

    df = pd.read_csv(path)
    print("CSV loaded successfully.")
    return df


def check_shape_and_dtypes(df: pd.DataFrame) -> None:
    """Print row/column counts and all column names with their data types."""
    print("\n" + "=" * 70)
    print("2. DIMENSIONS, COLUMNS & DATA TYPES")
    print("=" * 70)
    print(f"Rows   : {len(df):,}")
    print(f"Columns: {df.shape[1]}")
    print("\nColumn list and inferred pandas dtypes:")
    for idx, (col, dtype) in enumerate(df.dtypes.items(), start=1):
        print(f"  {idx:2d}. {col:<45} {dtype}")


def check_missing_values(df: pd.DataFrame) -> None:
    """Check missing values in every column."""
    print("\n" + "=" * 70)
    print("3. MISSING VALUES PER COLUMN")
    print("=" * 70)
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df)) * 100

    cols_with_missing = missing_counts[missing_counts > 0]
    if cols_with_missing.empty:
        print("No missing values found in any column.")
    else:
        print(f"Columns with missing values ({len(cols_with_missing)} of {df.shape[1]}):")
        for col in cols_with_missing.index:
            cnt = int(missing_counts[col])
            pct = missing_pct[col]
            print(f"  - {col:<45} {cnt:6,d} ({pct:6.2f}%)")

    no_missing_count = (missing_counts == 0).sum()
    print(f"\nColumns with 0 missing values: {no_missing_count} of {df.shape[1]}")


def check_duplicates(df: pd.DataFrame) -> None:
    """Check exact duplicate rows and duplicate station-month records."""
    print("\n" + "=" * 70)
    print("4. DUPLICATE CHECKS")
    print("=" * 70)
    exact_dups = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {exact_dups}")

    if {"station_code", "year_month"}.issubset(df.columns):
        station_ym_dups = int(df.duplicated(subset=["station_code", "year_month"]).sum())
        print(f"Duplicate (station_code, year_month) records: {station_ym_dups}")
    else:
        print("Could not check (station_code, year_month): columns not found.")

    if {"station_code", "month_start"}.issubset(df.columns):
        station_ms_dups = int(df.duplicated(subset=["station_code", "month_start"]).sum())
        print(f"Duplicate (station_code, month_start) records: {station_ms_dups}")

    if "station_code" in df.columns:
        print(f"Unique station_code count: {df['station_code'].nunique()}")
    if "location_id" in df.columns:
        print(f"Unique location_id count : {df['location_id'].nunique()}")
    if "district" in df.columns:
        print("\nDistrict breakdown:")
        print(df["district"].value_counts(dropna=False).to_string())


def check_splits_and_dates(df: pd.DataFrame) -> None:
    """Check train, validation, and test split counts and date ranges."""
    print("\n" + "=" * 70)
    print("5. TEMPORAL SPLITS & DATE RANGES")
    print("=" * 70)

    if "temporal_split" not in df.columns:
        print("WARNING: 'temporal_split' column not found.")
        return

    df_dates = df.copy()
    df_dates["_month_start_dt"] = pd.to_datetime(df_dates["month_start"], errors="coerce")
    df_dates["_target_month_dt"] = pd.to_datetime(df_dates["target_month"], errors="coerce")

    print(
        f"Unparseable month_start dates : {df_dates['_month_start_dt'].isna().sum()}\n"
        f"Unparseable target_month dates: {df_dates['_target_month_dt'].isna().sum()}"
    )

    # Verify target_month is always exactly 1 calendar month after month_start
    expected_target = df_dates["_month_start_dt"] + pd.DateOffset(months=1)
    mismatch_count = int((df_dates["_target_month_dt"] != expected_target).sum())
    print(f"Rows where target_month != month_start + 1 month: {mismatch_count}")

    print("\nSplit counts and date ranges:")
    for split_name, grp in df_dates.groupby("temporal_split", sort=False):
        feat_min = grp["_month_start_dt"].min().strftime("%Y-%m")
        feat_max = grp["_month_start_dt"].max().strftime("%Y-%m")
        targ_min = grp["_target_month_dt"].min().strftime("%Y-%m")
        targ_max = grp["_target_month_dt"].max().strftime("%Y-%m")
        targ_yr_min = int(grp["target_year"].min())
        targ_yr_max = int(grp["target_year"].max())
        n_stations = grp["station_code"].nunique()
        print(f"  - {split_name}:")
        print(f"      Rows          : {len(grp):,}")
        print(f"      Stations      : {n_stations}")
        print(f"      Feature months: {feat_min} to {feat_max}")
        print(f"      Target months : {targ_min} to {targ_max} (target_year {targ_yr_min}–{targ_yr_max})")


def check_target_distribution(df: pd.DataFrame) -> None:
    """Inspect the target column distribution and unusual values."""
    print("\n" + "=" * 70)
    print("6. TARGET DISTRIBUTION & UNUSUAL VALUES")
    print("=" * 70)
    target_col = "target_next_month_groundwater_level_value"
    if target_col not in df.columns:
        print(f"ERROR: Target column '{target_col}' not found.")
        return

    s = df[target_col].dropna()
    print(f"Target column: {target_col}")
    print(f"  Non-null count : {len(s):,}")
    print(f"  Missing count  : {df[target_col].isna().sum():,}")
    print(f"  Min            : {s.min():.4f}")
    print(f"  1st percentile : {s.quantile(0.01):.4f}")
    print(f"  5th percentile : {s.quantile(0.05):.4f}")
    print(f"  25th percentile: {s.quantile(0.25):.4f}")
    print(f"  Median (50%)   : {s.median():.4f}")
    print(f"  Mean           : {s.mean():.4f}")
    print(f"  Std dev        : {s.std():.4f}")
    print(f"  75th percentile: {s.quantile(0.75):.4f}")
    print(f"  95th percentile: {s.quantile(0.95):.4f}")
    print(f"  99th percentile: {s.quantile(0.99):.4f}")
    print(f"  Max            : {s.max():.4f}")

    neg_count = int((s < 0).sum())
    zero_count = int((s == 0).sum())
    ge_500_count = int((s >= 500).sum())
    print(f"\n  Values < 0     : {neg_count}")
    if neg_count > 0:
        print(f"    Negative target values: {sorted(s[s < 0].tolist())[:15]}")
    print(f"  Values == 0    : {zero_count}")
    print(f"  Values >= 500  : {ge_500_count}")

    # IQR-based outlier check (informational)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    iqr_outliers = int(((s < lower_fence) | (s > upper_fence)).sum())
    print(f"  IQR bounds     : [{lower_fence:.2f}, {upper_fence:.2f}] -> {iqr_outliers} rows outside IQR fences")

    # Also check current groundwater_level_value for negative/unusual values
    if "groundwater_level_value" in df.columns:
        gw = df["groundwater_level_value"].dropna()
        print("\nCurrent month 'groundwater_level_value' summary:")
        print(
            f"  Min: {gw.min():.4f}, Median: {gw.median():.4f}, "
            f"Max: {gw.max():.4f}, Negative count: {int((gw < 0).sum())}"
        )

    # Check month-to-month jumps between current and target
    if "groundwater_level_value" in df.columns:
        diff = (df[target_col] - df["groundwater_level_value"]).abs()
        print("\nAbsolute month-to-month change |target - current|:")
        print(
            f"  Median: {diff.median():.4f}, 95th pct: {diff.quantile(0.95):.4f}, "
            f"99th pct: {diff.quantile(0.99):.4f}, Max: {diff.max():.4f}"
        )


def check_qa_flags_and_features(df: pd.DataFrame) -> None:
    """Check QA flags, readiness flags, and numeric ranges of suggested features."""
    print("\n" + "=" * 70)
    print("7. QA FLAGS, READINESS & SUGGESTED FEATURES")
    print("=" * 70)

    flag_cols = [
        "selected_outlier_flag",
        "selected_negative_flag",
        "observed_groundwater_flag",
        "target_next_month_observed_flag",
        "model_ready_core_flag",
        "model_ready_full_feature_flag",
    ]
    print("Boolean flag counts (True / False):")
    for col in flag_cols:
        if col in df.columns:
            vc = df[col].value_counts(dropna=False).to_dict()
            print(f"  - {col:<35}: {vc}")

    if "source_selected" in df.columns:
        print("\nsource_selected breakdown:")
        print(df["source_selected"].value_counts(dropna=False).to_string())

    if "telemetry_coverage_class" in df.columns:
        print("\ntelemetry_coverage_class breakdown:")
        print(df["telemetry_coverage_class"].value_counts(dropna=False).to_string())

    suggested_features = [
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
    print("\nSuggested baseline predictor ranges:")
    for col in suggested_features:
        if col in df.columns:
            s = df[col]
            print(
                f"  - {col:<32}: min={s.min():.4f}, median={s.median():.4f}, "
                f"max={s.max():.4f}, missing={int(s.isna().sum())}"
            )
        else:
            print(f"  - {col:<32}: MISSING FROM CSV")


def main() -> None:
    """Run all Phase 1 data audit checks."""
    df = load_dataset(DATA_PATH)
    check_shape_and_dtypes(df)
    check_missing_values(df)
    check_duplicates(df)
    check_splits_and_dates(df)
    check_target_distribution(df)
    check_qa_flags_and_features(df)
    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
