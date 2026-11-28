"""Load synthetic forecasts into a dedicated, provenance-guarded MySQL database."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hydrolens.config import load_db_settings  # noqa: E402
from hydrolens.db import ForecastRepository  # noqa: E402


SYNTHETIC_DATABASE_NAME = "hydrolens_synthetic_demo_20261128"
SYNTHETIC_MODEL_NAME = "synthetic_demo_ridge_alpha_10"
SYNTHETIC_DATASET_ID = "hydrolens-synthetic-demo-v1"
MANIFEST_TABLE = "synthetic_pipeline_manifest"


def _server_url(settings: Any) -> URL:
    return URL.create(
        drivername="mysql+pymysql",
        username=settings.user,
        password=settings.password,
        host=settings.host,
        port=settings.port,
        query={"charset": "utf8mb4"},
    )


def _verify_forecast_file(path: Path) -> tuple[pd.DataFrame, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic forecasts not found: {path}")
    manifest_path = path.parents[1] / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Synthetic provenance manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("provenance", "").find("Entirely synthetic") != 0:
        raise ValueError("Refusing to load forecasts without an explicit synthetic provenance manifest.")
    seed = manifest.get("seed")
    if not isinstance(seed, int):
        raise ValueError("Synthetic provenance manifest has no valid fixed seed.")
    forecasts = pd.read_csv(path, dtype={"station_code": str})
    required = {
        "station_code",
        "latitude",
        "longitude",
        "forecast_origin",
        "predicted_groundwater_value",
    }
    missing = required - set(forecasts.columns)
    if missing:
        raise ValueError(f"Synthetic forecasts are missing columns: {sorted(missing)}")
    if forecasts.empty or not forecasts["station_code"].str.startswith("SYN-").all():
        raise ValueError("Refusing to load empty forecasts or rows without synthetic station IDs.")
    numeric = forecasts[["latitude", "longitude", "predicted_groundwater_value"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if numeric.isna().any().any():
        raise ValueError("Synthetic forecasts contain invalid numeric values.")
    return forecasts, seed


def load_synthetic_forecasts(data_root: Path) -> dict[str, int | str]:
    forecast_path = data_root / "model_ready" / "station_forecasts.csv"
    forecasts, seed = _verify_forecast_file(forecast_path)
    settings = load_db_settings()
    server_engine = create_engine(_server_url(settings), pool_pre_ping=True, future=True)
    database_created = False

    try:
        with server_engine.begin() as connection:
            existing = connection.execute(
                text(
                    "SELECT SCHEMA_NAME FROM INFORMATION_SCHEMA.SCHEMATA "
                    "WHERE SCHEMA_NAME = :schema_name"
                ),
                {"schema_name": SYNTHETIC_DATABASE_NAME},
            ).scalar_one_or_none()
            if existing is None:
                connection.execute(
                    text(
                        f"CREATE DATABASE `{SYNTHETIC_DATABASE_NAME}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                    )
                )
                database_created = True
    except SQLAlchemyError as exc:
        raise RuntimeError(
            f"Could not prepare the isolated synthetic MySQL database ({exc.__class__.__name__}). "
            "Check MySQL availability and database-creation permissions; credentials were not printed."
        ) from None
    finally:
        server_engine.dispose()

    synthetic_settings = replace(settings, database=SYNTHETIC_DATABASE_NAME)
    repository = ForecastRepository.from_env(synthetic_settings)
    try:
        if not database_created:
            if not inspect(repository.engine).has_table(MANIFEST_TABLE):
                raise RuntimeError(
                    f"Refusing to write to existing {SYNTHETIC_DATABASE_NAME}: "
                    "the synthetic provenance marker is absent."
                )
            with repository.engine.connect() as connection:
                existing_marker = connection.execute(
                    text(
                        f"SELECT dataset_id, seed FROM {MANIFEST_TABLE} "
                        "WHERE dataset_id = :dataset_id"
                    ),
                    {"dataset_id": SYNTHETIC_DATASET_ID},
                ).mappings().one_or_none()
            if existing_marker is None or int(existing_marker["seed"]) != seed:
                raise RuntimeError(
                    f"Refusing to write to existing {SYNTHETIC_DATABASE_NAME}: "
                    "its provenance marker does not match this synthetic dataset."
                )

        repository.ensure_schema()
        with repository.engine.begin() as connection:
            connection.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS {MANIFEST_TABLE} ("
                    "dataset_id VARCHAR(64) PRIMARY KEY, "
                    "seed INT NOT NULL, "
                    "provenance VARCHAR(128) NOT NULL)"
                )
            )
            if database_created:
                connection.execute(
                    text(
                        f"INSERT INTO {MANIFEST_TABLE} (dataset_id, seed, provenance) "
                        "VALUES (:dataset_id, :seed, :provenance)"
                    ),
                    {
                        "dataset_id": SYNTHETIC_DATASET_ID,
                        "seed": seed,
                        "provenance": "synthetic-only; no measured or held-out data",
                    },
                )
        count = repository.upsert_station_forecasts(
            forecasts,
            model_name=SYNTHETIC_MODEL_NAME,
        )
    except SQLAlchemyError as exc:
        raise RuntimeError(
            f"Synthetic forecast loading failed ({exc.__class__.__name__}); "
            f"only {SYNTHETIC_DATABASE_NAME} was targeted."
        ) from None
    finally:
        repository.engine.dispose()

    return {
        "database_name": SYNTHETIC_DATABASE_NAME,
        "forecast_count": count,
    }


def main() -> None:
    result = load_synthetic_forecasts(PROJECT_ROOT / "data" / "synthetic")
    print(
        f"Loaded {result['forecast_count']:,} synthetic forecasts into "
        f"{result['database_name']}."
    )


if __name__ == "__main__":
    main()
