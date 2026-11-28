"""Configuration loader for HydroLens FastAPI & MySQL backend."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from sqlalchemy.engine import URL


@dataclass(frozen=True)
class DatabaseSettings:
    """MySQL connection settings loaded from environment variables."""

    host: str
    port: int
    user: str
    password: str
    database: str

    def to_sqlalchemy_url(self) -> URL:
        """Build a safe SQLAlchemy MySQL+PyMySQL URL without string interpolation."""
        return URL.create(
            drivername="mysql+pymysql",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database,
            query={"charset": "utf8mb4"},
        )


def load_db_settings() -> DatabaseSettings:
    """Load MySQL settings from `.env` (if present) and environment variables."""
    load_dotenv(override=False)
    port_raw = os.getenv("MYSQL_PORT", "3306")
    try:
        port = int(port_raw)
    except ValueError:
        port = 3306

    return DatabaseSettings(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=port,
        user=os.getenv("MYSQL_USER", ""),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "hydrolens"),
    )
