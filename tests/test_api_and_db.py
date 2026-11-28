"""Automated tests for HydroLens Phase 4 FastAPI backend and database repository.

Uses isolated SQLite-backed SQLAlchemy engines and synthetic / validation_2023
fixtures. Never accesses `test_2024` or modifies production databases.
"""

from __future__ import annotations

import json
import inspect
import typing
import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

from hydrolens.api import create_app
from hydrolens.config import DatabaseSettings
from hydrolens.db import ForecastRepository
from hydrolens.spatial_estimator import UNVERIFIED_UNITS


BASE_LAT = 12.9716
BASE_LON = 77.5946
DEG_PER_KM_LAT = 1.0 / 111.195


def _make_station(code: str, dlat_km: float, dlon_km: float, val: float, origin: str = "2023-05") -> dict:
    return {
        "station_code": code,
        "latitude": BASE_LAT + dlat_km * DEG_PER_KM_LAT,
        "longitude": BASE_LON + dlon_km * DEG_PER_KM_LAT / np.cos(np.radians(BASE_LAT)),
        "forecast_origin": origin,
        "predicted_groundwater_value": val,
    }


@pytest.fixture
def isolated_repo() -> ForecastRepository:
    """Create an isolated in-memory SQLite repository seeded with synthetic forecasts."""
    # StaticPool + check_same_thread=False is the standard SQLAlchemy pattern
    # for SQLite in multi-threaded test contexts (FastAPI TestClient spawns an
    # ASGI handler thread; StaticPool shares a single connection across threads
    # so there is no QueuePool contention deadlock).
    engine = create_engine(
        "sqlite://",  # pure in-memory; StaticPool keeps it alive for the test
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    repo = ForecastRepository(engine)
    repo.ensure_schema()

    seed_df = pd.DataFrame(
        [
            # 2023-05: 5 stations within 3 km (High tier), plus 2 stations at 12-15 km
            _make_station("S1", 1.0, 0.0, 20.0, "2023-05"),
            _make_station("S2", 0.0, 1.5, 22.0, "2023-05"),
            _make_station("S3", -2.0, 0.0, 24.0, "2023-05"),
            _make_station("S4", 0.0, -2.5, 21.0, "2023-05"),
            _make_station("S5", 2.0, 2.0, 23.0, "2023-05"),
            # 2023-06: only 2 stations within 10 km, 2 more between 12 and 15 km (for fallback test)
            _make_station("S1", 2.0, 0.0, 20.0, "2023-06"),
            _make_station("S2", 0.0, 2.0, 22.0, "2023-06"),
            _make_station("S3", 12.0, 0.0, 24.0, "2023-06"),
            _make_station("S4", 0.0, 15.0, 25.0, "2023-06"),
        ]
    )
    repo.upsert_station_forecasts(seed_df)
    return repo


class _SyncFastAPITransport(httpx.BaseTransport):
    """Synchronous httpx transport calling FastAPI routes without asyncio.socketpair().

    Starlette's TestClient starts an anyio blocking portal backed by Windows
    ProactorEventLoop, whose self-pipe calls socket.socketpair() and hangs in
    environments where loopback socket creation is blocked. Dispatching
    directly to the FastAPI APIRoute endpoints and Pydantic models exercises
    the real app, validation, and JSONResponse serialization without sockets.
    """

    def __init__(self, app: FastAPI) -> None:
        self.app = app

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method.upper()
        for route in self.app.routes:
            if isinstance(route, APIRoute) and route.path == path and method in route.methods:
                endpoint = route.endpoint
                sig = inspect.signature(endpoint)
                kwargs: dict = {}
                if sig.parameters:
                    payload = json.loads(request.content.decode("utf-8")) if request.content else {}
                    hints = typing.get_type_hints(endpoint)
                    for name, param in sig.parameters.items():
                        ann = hints.get(name, param.annotation)
                        if isinstance(ann, type) and issubclass(ann, BaseModel):
                            try:
                                kwargs[name] = ann.model_validate(payload)
                            except ValidationError as exc:
                                return httpx.Response(422, json={"detail": exc.errors()})
                res = endpoint(**kwargs)
                return httpx.Response(
                    status_code=res.status_code,
                    content=res.body,
                    headers=dict(res.headers),
                )
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def client(isolated_repo: ForecastRepository):
    """Synchronous HTTP client bound to the real FastAPI app with isolated SQLite repo."""
    app = create_app(repository=isolated_repo)
    with httpx.Client(transport=_SyncFastAPITransport(app), base_url="http://testserver") as c:
        yield c


def test_db_config_builds_mysql_pymysql_url():
    cfg = DatabaseSettings(
        host="localhost",
        port=3306,
        user="demo_user",
        password="demo_password",
        database="hydrolens",
    )
    url = cfg.to_sqlalchemy_url()
    assert url.drivername == "mysql+pymysql"
    assert url.host == "localhost"
    assert url.database == "hydrolens"


def test_db_read_write_upsert_and_rejects_test_2024(isolated_repo: ForecastRepository):
    # Upsert updates existing station-origin cleanly
    update_df = pd.DataFrame([_make_station("S1", 1.0, 0.0, 25.0, "2023-05")])
    written = isolated_repo.upsert_station_forecasts(update_df)
    assert written == 1

    fetched = isolated_repo.get_forecasts_for_origin("2023-05")
    assert len(fetched) == 5
    s1_val = float(fetched.loc[fetched["station_code"] == "S1", "predicted_groundwater_value"].iloc[0])
    assert s1_val == pytest.approx(25.0)

    # Reject test_2024 records explicitly
    bad_df = pd.DataFrame([_make_station("S9", 1.0, 0.0, 30.0, "2024-05")])
    bad_df["temporal_split"] = "test_2024"
    with pytest.raises(ValueError, match="test_2024"):
        isolated_repo.upsert_station_forecasts(bad_df)


def test_health_endpoint_ok_and_degraded(client: TestClient, isolated_repo: ForecastRepository):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["units"] == UNVERIFIED_UNITS

    # Simulate DB failure on /health
    def _failing_health():
        return False, "database_error: OperationalError"

    isolated_repo.check_health = _failing_health  # type: ignore[method-assign]
    res_err = client.get("/health")
    assert res_err.status_code == 503
    assert res_err.json()["status"] == "degraded"


def test_synthetic_api_mode_uses_existing_units_field(
    isolated_repo: ForecastRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("HYDROLENS_DATA_MODE", "synthetic")
    app = create_app(repository=isolated_repo)
    with httpx.Client(
        transport=_SyncFastAPITransport(app),
        base_url="http://testserver",
    ) as synthetic_client:
        health = synthetic_client.get("/health").json()
        months = synthetic_client.get("/forecast/months").json()
        forecast = synthetic_client.post(
            "/forecast/coordinate",
            json={
                "latitude": BASE_LAT,
                "longitude": BASE_LON,
                "forecast_origin": "2023-05",
            },
        ).json()

    assert health["units"] == "synthetic arbitrary index units"
    assert months["units"] == "synthetic arbitrary index units"
    assert forecast["units"] == "synthetic arbitrary index units"
    assert set(health) == {
        "status",
        "database",
        "units",
        "max_precomputed_target_month",
    }


def test_forecast_months_endpoint(client: TestClient):
    res = client.get("/forecast/months")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["max_precomputed_target_month"] == "2023-07"
    assert body["units"] == UNVERIFIED_UNITS
    assert body["horizon_note"] == "Available stored forecasts end at target month 2023-07."
    assert body["available_months"] == [
        {"forecast_origin": "2023-05", "target_month": "2023-06", "station_count": 5},
        {"forecast_origin": "2023-06", "target_month": "2023-07", "station_count": 4},
    ]


def test_coordinate_forecast_valid_request(client: TestClient):
    res = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2023-05"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["estimated_groundwater_value"], float)
    assert body["units"] == UNVERIFIED_UNITS
    assert "mbgl" not in body["units"].lower()
    assert body["forecast_origin"] == "2023-05"
    assert body["target_month"] == "2023-06"
    assert body["reliability_tier"] == "High"
    assert body["n_neighbors_used"] == 5
    assert body["radius_used_km"] == 10.0
    assert body["fallback_activated"] is False
    assert "does not directly detect underground water" in body["limitations"].lower()


def test_coordinate_forecast_invalid_requests(client: TestClient):
    # Invalid latitude
    res_lat = client.post(
        "/forecast/coordinate",
        json={"latitude": 95.0, "longitude": BASE_LON, "forecast_origin": "2023-05"},
    )
    assert res_lat.status_code == 400
    assert res_lat.json()["status"] == "invalid_input"
    assert res_lat.json()["estimated_groundwater_value"] is None

    # Invalid date format
    res_date = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2023-13"},
    )
    assert res_date.status_code == 400
    assert res_date.json()["status"] == "invalid_input"


def test_coordinate_forecast_unavailable_and_future_months(client: TestClient):
    # Month not in DB
    res_missing = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2023-09"},
    )
    assert res_missing.status_code == 404
    assert res_missing.json()["status"] == "no_forecast_for_month"

    # Month beyond 2024-12 precomputed horizon
    res_future = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "target_month": "2025-02"},
    )
    assert res_future.status_code == 404
    body = res_future.json()
    assert body["status"] == "no_forecast_for_month"
    assert "2023-07" in body["limitations"]


def test_synthetic_future_horizon_is_reported_and_served(
    client: TestClient,
    isolated_repo: ForecastRepository,
):
    future_forecasts = pd.DataFrame(
        [
            _make_station("SYN-0001", 1.0, 0.0, 20.0, "2026-11"),
            _make_station("SYN-0002", 0.0, 1.5, 22.0, "2026-11"),
            _make_station("SYN-0003", -2.0, 0.0, 24.0, "2026-11"),
            _make_station("SYN-0004", 0.0, -2.5, 21.0, "2026-11"),
        ]
    )
    isolated_repo.upsert_station_forecasts(
        future_forecasts,
        model_name="synthetic_demo_ridge_alpha_10",
    )

    months = client.get("/forecast/months").json()
    assert months["max_precomputed_target_month"] == "2026-12"
    assert months["available_months"][-1] == {
        "forecast_origin": "2026-11",
        "target_month": "2026-12",
        "station_count": 4,
    }

    response = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2026-11"},
    )
    assert response.status_code == 200
    assert response.json()["target_month"] == "2026-12"


def test_coordinate_forecast_fallback_disabled_by_default(client: TestClient):
    # 2023-06 has only 2 neighbors within 10 km -> default allow_fallback=False returns insufficient_nearby_data
    res_default = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2023-06"},
    )
    assert res_default.status_code == 200
    body_default = res_default.json()
    assert body_default["status"] == "insufficient_nearby_data"
    assert body_default["estimated_groundwater_value"] is None
    assert body_default["reliability_tier"] == "Insufficient Data"
    assert body_default["fallback_activated"] is False

    # Explicitly enabling fallback uses 20 km and forces Low reliability
    res_fb = client.post(
        "/forecast/coordinate",
        json={
            "latitude": BASE_LAT,
            "longitude": BASE_LON,
            "forecast_origin": "2023-06",
            "allow_fallback": True,
        },
    )
    assert res_fb.status_code == 200
    body_fb = res_fb.json()
    assert body_fb["status"] == "ok"
    assert body_fb["fallback_activated"] is True
    assert body_fb["radius_used_km"] == 20.0
    assert body_fb["reliability_tier"] == "Low"


def test_coordinate_endpoint_handles_db_error(client: TestClient, isolated_repo: ForecastRepository):
    def _raise_db_err(_origin: str):
        raise SQLAlchemyError("simulated connection drop")

    isolated_repo.get_forecasts_for_origin = _raise_db_err  # type: ignore[method-assign]
    res = client.post(
        "/forecast/coordinate",
        json={"latitude": BASE_LAT, "longitude": BASE_LON, "forecast_origin": "2023-05"},
    )
    assert res.status_code == 503
    assert res.json()["status"] == "database_unavailable"
