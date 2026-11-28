"""Shared pytest fixtures and guards for HydroLens test suite.

This conftest is loaded BEFORE any test module is imported.  It patches
ForecastRepository.from_env so that the module-level ``app = create_app()``
in ``api.py`` never attempts a live MySQL connection during collection or
in any test that does not explicitly supply an ``isolated_repo`` fixture.
"""

from __future__ import annotations

import os
import pytest
from unittest.mock import patch
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool


# ---------------------------------------------------------------------------
# Ensure env vars are set so load_db_settings() never produces a bare URL
# that PyMySQL would try to dial.  These values are overridden per-test by
# the isolated_repo fixture which builds its own SQLite engine.
# ---------------------------------------------------------------------------
os.environ.setdefault("MYSQL_HOST", "127.0.0.1")
os.environ.setdefault("MYSQL_PORT", "3306")
os.environ.setdefault("MYSQL_USER", "test_user")
os.environ.setdefault("MYSQL_PASSWORD", "test_password")
os.environ.setdefault("MYSQL_DATABASE", "hydrolens_test")


# ---------------------------------------------------------------------------
# Session-scoped autouse patch: replace ForecastRepository.from_env with a
# factory that returns a fresh in-memory SQLite repo instead of connecting to
# MySQL.  This prevents the module-level ``app = create_app()`` in api.py
# from hanging on a TCP dial to 127.0.0.1:3306 during pytest collection.
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True, scope="session")
def _patch_from_env():
    """Patch ForecastRepository.from_env to use in-memory SQLite for all tests."""
    from hydrolens.db import ForecastRepository

    def _sqlite_repo(*_args, **_kwargs) -> ForecastRepository:
        engine = create_engine(
            "sqlite://",  # in-memory; StaticPool keeps it alive while engine exists
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
        repo = ForecastRepository(engine)
        repo.ensure_schema()
        return repo

    with patch.object(ForecastRepository, "from_env", side_effect=_sqlite_repo):
        yield
