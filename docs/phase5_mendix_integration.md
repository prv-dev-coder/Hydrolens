# HydroLens Phase 5 — Mendix integration specification

## Delivery status

The workspace contains a standalone React + TypeScript + Vite dashboard, but it does not contain a Mendix project (`.mpr`) or Mendix model files. The React dashboard and its live API integration were verified separately; this document remains an implementation specification for a Mendix runtime only and does not claim that Mendix pages or a connected Mendix dashboard have been built. The FastAPI contract and Phase 3 estimator are unchanged.

The acceptance checklist below is specifically for a future Mendix runtime. It is not a record of the separate React dashboard's live integration checks. Configure a valid MySQL database containing the approved prepared forecasts and run the checklist from the Mendix runtime before describing a Mendix dashboard as connected.

## Existing backend setup

From the repository root, set valid MySQL environment variables in the same PowerShell session (or create a root `.env` file manually). This checkout has no root `.env.example`; `frontend/.env.example` is frontend-only. Then start the backend:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MYSQL_HOST = "127.0.0.1"
$env:MYSQL_PORT = "3306"
$env:MYSQL_USER = "<your MySQL user>"
$env:MYSQL_PASSWORD = "<your MySQL password>"
$env:MYSQL_DATABASE = "hydrolens"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn hydrolens.api:app --host 127.0.0.1 --port 8000
```

The Mendix runtime must be able to reach the backend host. `127.0.0.1` only works when Mendix and FastAPI run on the same host. For a separately hosted Mendix runtime, configure a reachable backend URL and enable the required network and CORS policy at the deployment boundary; do not expose the service publicly as part of this phase.

## Proposed Mendix page and reusable widget structure

Create a responsive page `GroundwaterDashboard` with a compact top navigation/header and three content areas: search, forecast insight, and month availability. Use a single-column stack on narrow screens and a search/results two-column layout with the map and month panel below on wider screens.

| Area / reusable component | Mendix contents and behavior |
| --- | --- |
| `CoordinateSearch` | Latitude and longitude decimal inputs; month mode selector (`Forecast origin` / `Target month`); corresponding `YYYY-MM` month input backed by fetched availability; `Allow 20 km fallback` Boolean defaulting to false; Search action. Validate finite latitude in `[-90, 90]`, longitude in `[-180, 180]`, month format, and required values before calling the API. Show field-level validation text. |
| `ForecastSummaryCard` | On `status = ok`, show `estimated_groundwater_value` and its exact `units`, selected origin and target, tier badge, and an explicit “heuristic indicator, not a probability” note. Use distinct accessible colors/icons for High, Medium, Low, and Insufficient Data; never imply a guarantee. |
| `NeighborMetrics` | Show `n_neighbors_used`, nearest/farthest distance in km, `neighbor_disagreement_std`, `radius_used_km`, and `fallback_activated`. Display null metrics as “Unavailable”; show disagreement as a spread statistic, not a confidence interval. |
| `ForecastMap` | Plot only the user-entered coordinate, labelled “Search coordinate”. The current endpoint does not return station coordinates, so do not add station markers, station values, or inferred locations. Include an accessible textual coordinate summary if a map widget is not available. |
| `AvailableForecastMonths` | Populate from `GET /forecast/months`; list returned origin/target pairs and station count. Display `max_precomputed_target_month` and `horizon_note`. Months absent from the response are unavailable. Months after the maximum must be labelled unavailable; do not fabricate future/current availability. |
| `LimitationsNotice` | Persistent, visible notice: “Units are unverified source units.” “Reliability tiers are heuristic indicators, not probabilities.” “Estimates are regional neighborhood indicators, not exact site depth.” “This system does not detect underground water or predict borewell success or yield.” |
| `ApiStatusNotice` | Loading, connected, database unavailable, backend unreachable, and stale month-list states. Only set “Connected” following a successful live health response. |

Use an explicit loading state while each call is in flight, disable duplicate submission, and preserve the last successful forecast separately from the current request state. On a failed request, do not leave old numbers looking like a new result.

## Exact Mendix Studio Pro build steps

These steps are for implementing the page in a real Mendix app; no Mendix artifacts were available to edit in this workspace.

1. Create/open the Mendix app in Studio Pro. Add a module named `HydroLens` if the app does not already have a suitable module. Add a `GroundwaterDashboard` page using a responsive layout, then set it as the navigation home page.
2. In the `HydroLens` domain model, create non-persistent entities `ForecastRequest`, `ForecastResult`, `ForecastMonthsResponse`, and `AvailableForecastMonth`. Use the attributes in the REST/entity mappings below. Add a one-to-many association from `ForecastMonthsResponse` to `AvailableForecastMonth`. Keep nullable API metrics optional. Keep the request's `AllowFallback` Boolean default false.
3. Create a consumed REST service document named `HydroLensService` (module right-click > **Add other > Consumed REST service**) with operations `Health_GET`, `ForecastMonths_GET`, and `CoordinateForecast_POST`. Set a base URL parameter so the request microflows receive the configured `HydroLensBaseUrl`; use relative paths `/health`, `/forecast/months`, and `/forecast/coordinate`. Configure `Content-Type: application/json` and `Accept: application/json` for the POST. Studio Pro can generate JSON request/response structures from actual JSON responses; use the entity names listed here, then verify attribute types and optionality against the contract before saving.
4. Create microflows `ACT_HydroLens_Health`, `ACT_HydroLens_LoadMonths`, and `ACT_HydroLens_Forecast`. Each microflow calls its matching REST request. For `/forecast/coordinate`, construct the POST body from the input `ForecastRequest`; send exactly one of `ForecastOrigin` or `TargetMonth` and send `AllowFallback`. Do not put credentials or a fixed API host in the page or microflow.
5. Create an import mapping from the forecast JSON response to `ForecastResult`, and a months mapping from the months JSON response to `ForecastMonthsResponse` plus its child list. The generated JSON response structures may be used as source structures. Map response values only; do not create default forecast values or fallback months. If using the Consumed REST Service document's auto mapping, note that response mapping in its microflow is only available for HTTP 200. For non-200 JSON response bodies, use the microflow `Call REST service` activity as described in step 6.
6. For the robust status/error path, use the **Call REST service** microflow activity for each operation, set its location from the controlled `HydroLensBaseUrl` constant/environment value plus the fixed path, enable request timeout (10 seconds), and select **Store in an HTTP response** for success. On the HTTP 200 success path, inspect the mapped `Status` field because `POST /forecast/coordinate` returns HTTP 200 for both `ok` and `insufficient_nearby_data`. Add a custom error handler to every call. In the error handler, enable **Store message body in `$latestHttpResponse`**, inspect `$latestHttpResponse/StatusCode`, and parse JSON content into the appropriate error mapping when a body exists. Route 400 to field/request validation text, 404 to unavailable month (`no_forecast_for_month`), 503 to the database-unavailable state, and exceptions without a response to network/timeout state. Keep technical `detail` out of end-user messaging. This path is needed because Mendix routes unsuccessful HTTP statuses to the activity error handler. See the official [Call REST Service](https://docs.mendix.com/refguide/call-rest-action/) guidance.
7. Create page data and microflow input/output parameters from those non-persistent entities. Add the reusable widgets listed above as snippets or pluggable/reusable page components. Wire page load to health and months calls; wire Search to client-side validation and then the forecast microflow. Set a loading Boolean before the call and clear it on both success and error paths.
8. For `AvailableForecastMonths`, populate a selector from the returned response objects. When a month is absent, show it as unavailable; compare target month to the returned `MaxPrecomputedTargetMonth` only to display the horizon warning. Never synthesize a month row.
9. Configure the map with only the form's latitude/longitude marker. The current response contains no station coordinate list, so there is no station-marker mapping to build.
10. Run the app in Studio Pro, configure the base URL for the runtime's network location, then execute the endpoint acceptance checklist below from the Mendix runtime. The REST service editor's Send button is useful for contract inspection, but it does not prove the running Mendix runtime can reach the API.

Mendix's current [Consumed REST Service](https://docs.mendix.com/refguide/consumed-rest-service/) documentation describes creating the service document, configuring a dynamic base URL, and generating JSON structures. That feature is GA on Windows, while OpenAPI import is documented as beta; use manual requests if the chosen Studio Pro version does not support the import workflow. The alternative **Call REST service** microflow action supports custom error handlers and the HTTP response body for failures, which is necessary for this API's JSON 400/404/503 bodies.

## REST service configuration

Create one configurable constant/environment setting `HydroLensBaseUrl` (for local development, `http://127.0.0.1:8000`). Do not embed the host in page logic. Configure a request timeout (for example, 10 seconds) and surface timeout/network errors as “HydroLens API could not be reached. Check the configured backend URL and try again.”

| Operation | Method and path | Request | Expected responses |
| --- | --- | --- | --- |
| Health check | `GET {HydroLensBaseUrl}/health` | None | `200`: `status`, `database`, `units`, `max_precomputed_target_month`; `503`: database degraded. |
| Available months | `GET {HydroLensBaseUrl}/forecast/months` | None | `200`: `status`, `available_months[]` (`forecast_origin`, `target_month`, `station_count`), `max_precomputed_target_month`, `units`, `horizon_note`; `503`: `database_unavailable` and `detail`. |
| Coordinate estimate | `POST {HydroLensBaseUrl}/forecast/coordinate` | JSON below | `200`: estimate and metrics (`status = ok`) or `insufficient_nearby_data`; `400`: `invalid_input`; `404`: `no_forecast_for_month` (no forecast for requested month); `503`: database unavailable. Network/timeouts have no API response body. |

Coordinate request when selecting an origin:

```json
{
  "latitude": 12.9716,
  "longitude": 77.5946,
  "forecast_origin": "2023-05",
  "allow_fallback": false
}
```

When selecting a target month, send `target_month` instead of `forecast_origin`. Do not send both; the API accepts either one and resolves the adjacent month. The fallback toggle maps directly to `allow_fallback`, and must default to `false`.

### Forecast response mapping

Map the JSON response to a Mendix non-persistent `ForecastResult` entity. All numeric metrics should be nullable (including `estimated_groundwater_value`, distances, disagreement, and `radius_used_km`). Keep the status and tier as strings; do not assume every response has a value estimate.

| JSON field | Mendix attribute | Type / display |
| --- | --- | --- |
| `status` | `Status` | String; `ok`, `invalid_input`, `no_forecast_for_month`, `insufficient_nearby_data`, or `database_unavailable` depending on response path. |
| `estimated_groundwater_value` | `EstimatedGroundwaterValue` | Decimal, nullable. |
| `units` | `Units` | String, render verbatim. |
| `forecast_origin` | `ForecastOrigin` | String `YYYY-MM`, nullable. |
| `target_month` | `TargetMonth` | String `YYYY-MM`, nullable. |
| `reliability_tier` | `ReliabilityTier` | String; High, Medium, Low, Insufficient Data. |
| `n_neighbors_used` | `NeighborCount` | Integer. |
| `nearest_neighbor_km` | `NearestNeighborKm` | Decimal, nullable. |
| `farthest_neighbor_km` | `FarthestNeighborKm` | Decimal, nullable. |
| `neighbor_disagreement_std` | `NeighborDisagreementStd` | Decimal, nullable. |
| `radius_used_km` | `RadiusUsedKm` | Decimal, nullable. |
| `fallback_activated` | `FallbackActivated` | Boolean. |
| `limitations` | `Limitations` | String, render alongside the persistent limitations notice. |

Request entity `ForecastRequest`: `Latitude` (Decimal), `Longitude` (Decimal), `ForecastOrigin` (String, optional), `TargetMonth` (String, optional), and `AllowFallback` (Boolean, default false). Add microflow validation that exactly one of the two month fields is provided and matches `YYYY-MM`; coordinate range/finite checks occur before the request. Construct the outgoing JSON with the API's snake_case field names. The `ForecastResult` error/status import mapping uses the same response field mappings as the successful result; a response body may omit fields, so every field except status should be optional.

Month response entity mappings: `ForecastMonthsResponse.Status` (String), `MaxPrecomputedTargetMonth` (String), `Units` (String), `HorizonNote` (String); `AvailableForecastMonth.ForecastOrigin` and `.TargetMonth` (String), `.StationCount` (Integer). The list comes only from `available_months` in the actual response.

Map month entries to a non-persistent `AvailableForecastMonth` entity (`ForecastOrigin` string, `TargetMonth` string, `StationCount` integer). Map the top-level response to a `ForecastMonthsResponse` (`Status`, `MaxPrecomputedTargetMonth`, `Units`, `HorizonNote`) and associate the entry list. Do not hardcode example README values as dashboard results.

## Error, empty, and loading states

| Condition | Dashboard behavior |
| --- | --- |
| Before request / in flight | Show neutral empty state, then a clear spinner/loading label; disable Search while pending. |
| `200`, `status = ok` | Render the result and all returned metrics; use the backend tier verbatim. |
| `404`, `no_forecast_for_month` | Show “No forecast is available for this month.” If the response says the requested target is beyond the precomputed horizon, show the backend's horizon limitation verbatim. |
| `200`, `insufficient_nearby_data` | Show “Insufficient nearby station data for this coordinate and month.” Display returned neighbor count, radius, and any available distances; the tier is Insufficient Data. Explain that enabling fallback allows a 20 km search and can produce Low reliability. |
| `400`, `invalid_input` | Show the API's `limitations` text as the request error and preserve field validation. |
| `503` / `database_unavailable` / health degraded | Show “Forecast service is temporarily unavailable because its database could not be queried.” Keep technical `detail` out of the main user message; optionally log it for diagnostics. |
| Network failure / timeout / non-JSON response | Show an API unreachable error, keep the URL configurable, and offer retry. Do not show a stale result as current. |
| Month list failure | Show a retryable unavailable state; do not substitute sample months. Search can only proceed with a valid manually entered month, but the result must still reflect API availability. |

## Endpoint verification and acceptance checklist

The checklist below has not been run from a Mendix runtime. Once FastAPI is running with a valid configured database, verify from the Mendix runtime/network context:

1. `GET /health` returns `200` and the UI displays the connected state only after the response is received.
2. `GET /forecast/months` populates only returned month pairs and presents the actual maximum horizon.
3. `POST /forecast/coordinate` with a returned available origin shows mapped estimate/metrics; repeat with `allow_fallback: false` and verify the default is preserved.
4. Submit a valid month beyond the returned maximum and confirm the dashboard shows the API's unavailable/horizon response, without creating a future forecast.
5. Verify `400`, `404`, `503`, timeout, and offline handling; verify the map shows only the entered coordinate.
6. Confirm all limitation language is visible and tier colors have text labels for accessibility.

Record the timestamp, configured base URL (without credentials), HTTP status, and result for each endpoint call in the Phase 5 test record. Do not mark the dashboard connected until these calls pass in the target Mendix runtime.

## Contract limitation: station map markers

The existing `POST /forecast/coordinate` response contains aggregate neighbor count and distance/disagreement metrics, but no station identifiers or coordinates. `GET /forecast/months` returns counts only. Therefore the current API supports a searched-coordinate map pin and metric summary, not nearby monitoring-station markers. This specification does not propose invented points or an unapproved API change.
