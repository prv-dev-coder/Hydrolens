"""MySQL / SQLAlchemy repository for prepared HydroLens station forecasts."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from .config import DatabaseSettings, load_db_settings
from .spatial_estimator import UNVERIFIED_UNITS, _shift_year_month


DEFAULT_MAX_PRECOMPUTED_TARGET_MONTH = "2024-12"


class ForecastRepository:
    """Parameterized database repository for `station_forecasts`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @classmethod
    def from_env(cls, settings: DatabaseSettings | None = None) -> "ForecastRepository":
        """Create repository from environment settings using MySQL+PyMySQL."""
        cfg = settings or load_db_settings()
        engine = create_engine(cfg.to_sqlalchemy_url(), pool_pre_ping=True, future=True)
        return cls(engine)

    def ensure_schema(self) -> None:
        """Create `station_forecasts` table if it does not exist."""
        dialect = self.engine.dialect.name
        if dialect == "sqlite":
            ddl = """
            CREATE TABLE IF NOT EXISTS station_forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                station_code TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                forecast_origin TEXT NOT NULL,
                target_month TEXT NOT NULL,
                predicted_groundwater_value REAL NOT NULL,
                units TEXT NOT NULL DEFAULT 'unverified source units',
                model_name TEXT NOT NULL DEFAULT 'ridge_alpha_10',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (station_code, forecast_origin)
            )
            """
        else:
            ddl = """
            CREATE TABLE IF NOT EXISTS station_forecasts (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                station_code VARCHAR(32) NOT NULL,
                latitude DOUBLE NOT NULL,
                longitude DOUBLE NOT NULL,
                forecast_origin CHAR(7) NOT NULL,
                target_month CHAR(7) NOT NULL,
                predicted_groundwater_value DOUBLE NOT NULL,
                units VARCHAR(64) NOT NULL DEFAULT 'unverified source units',
                model_name VARCHAR(64) NOT NULL DEFAULT 'ridge_alpha_10',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_station_origin (station_code, forecast_origin),
                INDEX idx_forecast_origin (forecast_origin),
                INDEX idx_target_month (target_month)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        with self.engine.begin() as conn:
            conn.execute(text(ddl))

    def check_health(self) -> tuple[bool, str]:
        """Check database connectivity with a lightweight parameterized query."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, "connected"
        except SQLAlchemyError as exc:
            return False, f"database_error: {exc.__class__.__name__}"

    def upsert_station_forecasts(
        self,
        forecasts_df: pd.DataFrame,
        model_name: str = "ridge_alpha_10",
    ) -> int:
        """Insert or update prepared station forecasts using parameterized SQL."""
        required = {
            "station_code",
            "latitude",
            "longitude",
            "forecast_origin",
            "predicted_groundwater_value",
        }
        missing = required - set(forecasts_df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        if "temporal_split" in forecasts_df.columns and (
            forecasts_df["temporal_split"] == "test_2024"
        ).any():
            raise ValueError("test_2024 records must not be loaded into the prototype database.")

        records = []
        for _, row in forecasts_df.iterrows():
            origin = str(row["forecast_origin"])
            target = (
                str(row["target_month"])
                if "target_month" in forecasts_df.columns and pd.notna(row["target_month"])
                else _shift_year_month(origin, 1)
            )
            records.append(
                {
                    "station_code": str(row["station_code"]),
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "forecast_origin": origin,
                    "target_month": target,
                    "predicted_groundwater_value": float(row["predicted_groundwater_value"]),
                    "units": UNVERIFIED_UNITS,
                    "model_name": model_name,
                }
            )

        if not records:
            return 0

        if self.engine.dialect.name == "sqlite":
            stmt = text(
                """
                INSERT INTO station_forecasts (
                    station_code, latitude, longitude, forecast_origin,
                    target_month, predicted_groundwater_value, units, model_name
                ) VALUES (
                    :station_code, :latitude, :longitude, :forecast_origin,
                    :target_month, :predicted_groundwater_value, :units, :model_name
                )
                ON CONFLICT(station_code, forecast_origin) DO UPDATE SET
                    latitude = excluded.latitude,
                    longitude = excluded.longitude,
                    target_month = excluded.target_month,
                    predicted_groundwater_value = excluded.predicted_groundwater_value,
                    units = excluded.units,
                    model_name = excluded.model_name
                """
            )
        else:
            stmt = text(
                """
                INSERT INTO station_forecasts (
                    station_code, latitude, longitude, forecast_origin,
                    target_month, predicted_groundwater_value, units, model_name
                ) VALUES (
                    :station_code, :latitude, :longitude, :forecast_origin,
                    :target_month, :predicted_groundwater_value, :units, :model_name
                )
                ON DUPLICATE KEY UPDATE
                    latitude = VALUES(latitude),
                    longitude = VALUES(longitude),
                    target_month = VALUES(target_month),
                    predicted_groundwater_value = VALUES(predicted_groundwater_value),
                    units = VALUES(units),
                    model_name = VALUES(model_name)
                """
            )

        with self.engine.begin() as conn:
            conn.execute(stmt, records)
        return len(records)

    def list_available_months(self) -> list[dict[str, object]]:
        """Return available forecast_origin / target_month pairs ordered chronologically."""
        stmt = text(
            """
            SELECT forecast_origin, target_month, COUNT(*) AS station_count
            FROM station_forecasts
            GROUP BY forecast_origin, target_month
            ORDER BY forecast_origin ASC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [
            {
                "forecast_origin": str(r["forecast_origin"]),
                "target_month": str(r["target_month"]),
                "station_count": int(r["station_count"]),
            }
            for r in rows
        ]

    def get_max_target_month(self) -> str | None:
        """Return the latest target month stored in this repository, if any."""
        stmt = text("SELECT MAX(target_month) FROM station_forecasts")
        with self.engine.connect() as conn:
            value = conn.execute(stmt).scalar_one_or_none()
        return str(value) if value is not None else None

    def get_forecasts_for_origin(self, forecast_origin: str) -> pd.DataFrame:
        """Fetch prepared station forecasts for a single forecast_origin."""
        stmt = text(
            """
            SELECT station_code, latitude, longitude, forecast_origin,
                   predicted_groundwater_value
            FROM station_forecasts
            WHERE forecast_origin = :forecast_origin
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"forecast_origin": forecast_origin}).mappings().all()

        if not rows:
            return pd.DataFrame(
                columns=[
                    "station_code",
                    "latitude",
                    "longitude",
                    "forecast_origin",
                    "predicted_groundwater_value",
                ]
            )
        return pd.DataFrame([dict(r) for r in rows])
