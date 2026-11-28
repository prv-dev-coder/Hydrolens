# HydroLens — Spatial Groundwater Coordinate Estimator & FastAPI Prototype

Prototype backend and standalone spatial coordinate estimator implementing the approved Phase 3 design ([`reports/phase3_coordinate_estimator_design.md`](reports/phase3_coordinate_estimator_design.md)) and Phase 4 FastAPI + MySQL prototype.

> **Important Scope & Scientific Notices:**
> - **Unverified units & datum:** All values are reported in `unverified source units` (never labelled `mbgl`).
> - **Regional indicator only:** Does not directly detect underground water, predict borewell success, or estimate sustainable yield.
> - **Precomputed data horizon:** `GET /forecast/months` reports month pairs actually stored in the configured database and its latest target month. The API does not generate forecasts when queried; newer targets require upstream feature ingestion and precomputation.
> - **Prototype data boundary:** `test_2024` records are excluded from model fitting, forecast generation, and database seeding. The loader reads the combined source CSV but fits only on `train_2016_2022` and generates stored forecasts only for `validation_2023`.

---

## Project Structure

- `src/hydrolens/spatial_estimator.py` — Standalone IDW coordinate estimator + Ridge (`alpha=10.0`) adapter
- `src/hydrolens/config.py` — Environment-based MySQL configuration loader
- `src/hydrolens/db.py` — Parameterized SQLAlchemy repository (`ForecastRepository`)
- `src/hydrolens/api.py` — FastAPI application (`/health`, `/forecast/months`, `/forecast/coordinate`)
- `src/hydrolens/synthetic_pipeline.py` — Deterministic, synthetic-only source generation and preparation
- `sql/001_create_station_forecasts.sql` — MySQL 8.0 schema DDL
- `scripts/load_forecasts_to_mysql.py` — Loads `validation_2023` Ridge forecasts into MySQL
- `scripts/synthetic/` — Generates synthetic train/validation/operational data and loads forecasts into an isolated demo database
- `tests/test_spatial_estimator.py` — Unit & integration tests for the spatial estimator
- `tests/test_api_and_db.py` — Isolated tests for FastAPI endpoints and DB read/write behavior

---

## Phase 4 Setup (MySQL + FastAPI)

1. **Create a Python environment and install backend/test dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Configure MySQL for this PowerShell session** (or create a root `.env` file manually). This checkout does not include a root `.env.example`; `frontend/.env.example` is only for the frontend and contains no database settings.
   ```powershell
   $env:MYSQL_HOST = "127.0.0.1"
   $env:MYSQL_PORT = "3306"
   $env:MYSQL_USER = "<your MySQL user>"
   $env:MYSQL_PASSWORD = "<your MySQL password>"
   $env:MYSQL_DATABASE = "hydrolens"
   ```
   Keep credentials private. These environment variables remain available to commands run from the same PowerShell session.

3. **Create the MySQL database & table:**
   Run [`sql/001_create_station_forecasts.sql`](sql/001_create_station_forecasts.sql) against your MySQL database (or let `load_forecasts_to_mysql.py` create the table via `ensure_schema()`).

4. **Only when initializing an empty database**, load `validation_2023` station forecasts into MySQL:
   ```powershell
   .\.venv\Scripts\python.exe scripts/load_forecasts_to_mysql.py
   ```
   Do not rerun this loader blindly against an existing database; it upserts forecast rows.

5. **Start the FastAPI server locally:**
   ```powershell
   $env:PYTHONPATH = "src"
   .\.venv\Scripts\python.exe -m uvicorn hydrolens.api:app --host 127.0.0.1 --port 8000
   ```

---

## Sample API Requests & Responses

The bodies below illustrate the API response shape only. Their values and month counts are not current database results; the dashboard uses only values returned by the configured API.

### `GET /health`
```json
{
  "status": "ok",
  "database": "connected",
  "units": "unverified source units",
  "max_precomputed_target_month": "YYYY-MM"
}
```

### `GET /forecast/months`
```json
{
  "status": "ok",
  "available_months": [
    {
      "forecast_origin": "2023-05",
      "target_month": "2023-06",
      "station_count": 129
    }
  ],
  "max_precomputed_target_month": "YYYY-MM",
  "units": "unverified source units",
  "horizon_note": "Available stored forecasts end at target month YYYY-MM."
}
```

### `POST /forecast/coordinate`
Request:
```json
{
  "latitude": 12.9716,
  "longitude": 77.5946,
  "forecast_origin": "2023-05",
  "allow_fallback": false
}
```

Response (`200 OK`):
```json
{
  "status": "ok",
  "estimated_groundwater_value": 24.85,
  "units": "unverified source units",
  "forecast_origin": "2023-05",
  "target_month": "2023-06",
  "reliability_tier": "Medium",
  "n_neighbors_used": 7,
  "nearest_neighbor_km": 2.41,
  "farthest_neighbor_km": 9.18,
  "neighbor_disagreement_std": 18.32,
  "radius_used_km": 10.0,
  "fallback_activated": false,
  "limitations": "Regional neighborhood indicator only (not an exact site depth). Does not directly detect underground water, predict borewell success, or estimate sustainable yield. Groundwater units and datum are unverified."
}
```

---

## Running All Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Phase 5 React + Vite Dashboard

The standalone React + TypeScript + Vite frontend is in [`frontend/`](frontend/). From that directory, install dependencies and start the development server:

```powershell
npm ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Set VITE_API_BASE_URL to the reachable FastAPI base URL in .env.
npm run dev
```

The frontend reads only live API responses; it does not supply forecast values, available months, or station coordinates. The API URL is configurable with `VITE_API_BASE_URL` (default: `http://127.0.0.1:8000`). FastAPI allows the Vite localhost origins by default; set `HYDROLENS_CORS_ORIGINS` to a comma-separated list of deployed frontend origins when hosting the frontend elsewhere.

When using the isolated synthetic demo API, set `HYDROLENS_DATA_MODE=synthetic`; the API labels the existing `units` field, and the dashboard automatically displays a persistent synthetic-data notice and arbitrary-index label. `VITE_DATA_MODE=synthetic` is also available as an explicit frontend override. See [`data/synthetic/README.md`](data/synthetic/README.md) for generation, isolated MySQL loading, and run instructions. The synthetic pipeline uses the approved feature schema and fixed Ridge estimator; it does not use or alter the original model-ready dataset.

Run frontend checks from `frontend/` with `npm test` and `npm run build`. The existing Mendix integration specification remains available in [`docs/phase5_mendix_integration.md`](docs/phase5_mendix_integration.md); no Mendix artifacts are included in this workspace.
