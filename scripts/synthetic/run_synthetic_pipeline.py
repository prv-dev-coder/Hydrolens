"""Generate, prepare, train, and forecast using synthetic-only inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hydrolens.synthetic_pipeline import (  # noqa: E402
    SYNTHETIC_SEED,
    run_synthetic_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SYNTHETIC_SEED)
    parser.add_argument("--stations", type=int, default=49)
    parser.add_argument("--grid-size", type=int, default=6)
    parser.add_argument(
        "--load-mysql",
        action="store_true",
        help="Create/use only the dedicated synthetic database after generation.",
    )
    args = parser.parse_args()

    forecasts, metrics = run_synthetic_pipeline(
        PROJECT_ROOT / "data" / "synthetic",
        seed=args.seed,
        station_count=args.stations,
        grid_size=args.grid_size,
    )
    print(f"Synthetic station forecasts generated: {len(forecasts):,}")
    print(f"Synthetic validation rows: {int(metrics['validation_rows']):,}")
    print(
        "Synthetic validation MAE/RMSE: "
        f"{metrics['validation_mae_synthetic_units']:.4f} / "
        f"{metrics['validation_rmse_synthetic_units']:.4f} arbitrary index units"
    )
    print("These metrics are generated-scenario checks, not scientific calibration.")

    if args.load_mysql:
        from load_synthetic_forecasts import load_synthetic_forecasts

        loaded = load_synthetic_forecasts(PROJECT_ROOT / "data" / "synthetic")
        print(
            f"Loaded {loaded['forecast_count']:,} synthetic rows into "
            f"{loaded['database_name']}."
        )


if __name__ == "__main__":
    main()
