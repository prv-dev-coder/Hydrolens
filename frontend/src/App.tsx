import { useEffect, useRef, useState } from "react";
import {
  fetchForecastMonths,
  fetchHealth,
  getApiBaseUrl,
  isApiClientError,
  postCoordinateForecast,
} from "./api/client";
import { ApiStatusNotice, type BackendHealthState } from "./components/ApiStatusNotice";
import {
  AvailableForecastMonths,
  type MonthsLoadState,
} from "./components/AvailableForecastMonths";
import { CoordinateSearch } from "./components/CoordinateSearch";
import { ForecastMap } from "./components/ForecastMap";
import { ForecastSummaryCard } from "./components/ForecastSummaryCard";
import {
  INTRO_SESSION_KEY,
  IntroVideoOverlay,
  shouldShowIntroOnLoad,
} from "./components/IntroVideoOverlay";
import { LimitationsNotice } from "./components/LimitationsNotice";
import { NeighborMetrics } from "./components/NeighborMetrics";
import type {
  AvailableForecastMonth,
  CoordinateForecastRequest,
  CoordinateForecastResponse,
  MonthSearchMode,
} from "./types/api";

const API_BASE_URL = getApiBaseUrl();
// Existing synthetic station SYN-0025, verified with the normal 10 km estimator radius.
const INITIAL_DEMO_COORDINATE = {
  latitude: "12.9686630622",
  longitude: "77.5894037082",
};
const YEAR_MONTH_PATTERN = /^(\d{4})-(0[1-9]|1[0-2])$/;

function getNextMonth(yearMonth: string): string | null {
  const match = YEAR_MONTH_PATTERN.exec(yearMonth);
  if (!match) return null;

  let year = Number(match[1]);
  let month = Number(match[2]) + 1;
  if (month > 12) {
    if (year === 9999) return null;
    year += 1;
    month = 1;
  }
  return `${String(year).padStart(4, "0")}-${String(month).padStart(2, "0")}`;
}

function getLatestAvailableMonth(
  availableMonths: AvailableForecastMonth[]
): AvailableForecastMonth | undefined {
  return availableMonths
    .filter(
      (month) =>
        getNextMonth(month.forecast_origin) === month.target_month &&
        Number.isInteger(month.station_count) &&
        month.station_count > 0
    )
    .sort((a, b) => a.forecast_origin.localeCompare(b.forecast_origin))
    .at(-1);
}

export function App() {
  const [isIntroOpen, setIsIntroOpen] = useState(shouldShowIntroOnLoad);
  const [isIntroClosing, setIsIntroClosing] = useState(false);
  const [latitude, setLatitude] = useState(INITIAL_DEMO_COORDINATE.latitude);
  const [longitude, setLongitude] = useState(INITIAL_DEMO_COORDINATE.longitude);
  const [monthMode, setMonthMode] = useState<MonthSearchMode>("forecast_origin");
  const [monthValue, setMonthValue] = useState("");
  const [allowFallback, setAllowFallback] = useState(false);
  const [isSearchOpen, setIsSearchOpen] = useState(
    () => typeof window === "undefined" || window.innerWidth > 680
  );
  const [health, setHealth] = useState<BackendHealthState>({ state: "loading" });
  const [months, setMonths] = useState<MonthsLoadState>({ state: "loading" });
  const [result, setResult] = useState<CoordinateForecastResponse | null>(null);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const [isForecastLoading, setIsForecastLoading] = useState(false);
  const hasManuallySelectedMonth = useRef(false);
  const initialForecastRequested = useRef(false);
  const monthModeRef = useRef(monthMode);
  const introCloseTimer = useRef<number | null>(null);
  const introReplayButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isIntroOpen) return;
    try {
      window.sessionStorage.setItem(INTRO_SESSION_KEY, "true");
    } catch (error) {
      console.warn("Could not save HydroLens intro session state.", error);
    }
  }, [isIntroOpen]);

  useEffect(
    () => () => {
      if (introCloseTimer.current !== null) {
        window.clearTimeout(introCloseTimer.current);
      }
    },
    []
  );

  useEffect(() => {
    if (!isIntroOpen) introReplayButton.current?.focus();
  }, [isIntroOpen]);

  function closeIntro() {
    if (introCloseTimer.current !== null) {
      window.clearTimeout(introCloseTimer.current);
    }
    const prefersReducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReducedMotion) {
      setIsIntroOpen(false);
      setIsIntroClosing(false);
      introCloseTimer.current = null;
      return;
    }

    setIsIntroClosing(true);
    introCloseTimer.current = window.setTimeout(() => {
      setIsIntroOpen(false);
      setIsIntroClosing(false);
      introCloseTimer.current = null;
    }, 380);
  }

  function replayIntro() {
    if (introCloseTimer.current !== null) {
      window.clearTimeout(introCloseTimer.current);
      introCloseTimer.current = null;
    }
    setIsIntroClosing(false);
    setIsIntroOpen(true);
  }

  const isSyntheticDemo =
    import.meta.env.VITE_DATA_MODE === "synthetic" ||
    (health.state === "connected" &&
      health.health.units === "synthetic arbitrary index units");

  async function refreshHealth() {
    setHealth({ state: "loading" });
    try {
      const { data } = await fetchHealth(API_BASE_URL);
      setHealth(
        data.status === "ok"
          ? { state: "connected", health: data }
          : {
              state: "database_unavailable",
              message:
                "Forecast service is temporarily unavailable because its database could not be queried.",
            }
      );
    } catch (error) {
      if (isApiClientError(error) && error.kind === "database_unavailable") {
        setHealth({ state: "database_unavailable", message: error.message });
      } else {
        setHealth({
          state: "unreachable",
          message: isApiClientError(error)
            ? error.message
            : "HydroLens API could not be reached. Check the configured backend URL and try again.",
        });
      }
    }
  }

  async function refreshMonths() {
    setMonths({ state: "loading" });
    try {
      const data = await fetchForecastMonths(API_BASE_URL);
      setMonths({ state: "loaded", data });
      const latestMonth = getLatestAvailableMonth(data.available_months ?? []);
      if (latestMonth) {
        setMonthValue((current) =>
          hasManuallySelectedMonth.current || current
            ? current
            : monthModeRef.current === "forecast_origin"
              ? latestMonth.forecast_origin
              : latestMonth.target_month
        );
      }
    } catch (error) {
      setMonths({
        state: "error",
        message: isApiClientError(error)
          ? error.message
          : "Available forecast months could not be loaded. Please try again.",
      });
    }
  }

  useEffect(() => {
    void refreshHealth();
    void refreshMonths();
  }, []);

  async function submitForecast(request: CoordinateForecastRequest) {
    setIsForecastLoading(true);
    setForecastError(null);
    setResult(null);
    try {
      const response = await postCoordinateForecast(request, API_BASE_URL);
      setResult(response);
    } catch (error) {
      setForecastError(
        isApiClientError(error)
          ? error.message
          : "The forecast request could not be completed. Please try again."
      );
    } finally {
      setIsForecastLoading(false);
    }
  }

  useEffect(() => {
    if (
      months.state !== "loaded" ||
      initialForecastRequested.current ||
      !monthValue
    ) {
      return;
    }

    const requestCoordinates = {
      latitude: Number(latitude),
      longitude: Number(longitude),
    };
    if (
      !Number.isFinite(requestCoordinates.latitude) ||
      requestCoordinates.latitude < -90 ||
      requestCoordinates.latitude > 90 ||
      !Number.isFinite(requestCoordinates.longitude) ||
      requestCoordinates.longitude < -180 ||
      requestCoordinates.longitude > 180
    ) {
      return;
    }

    initialForecastRequested.current = true;
    void submitForecast({
      ...requestCoordinates,
      allow_fallback: false,
      ...(monthMode === "forecast_origin"
        ? { forecast_origin: monthValue }
        : { target_month: monthValue }),
    });
  }, [latitude, longitude, monthMode, monthValue, months]);

  function selectMonth(month: AvailableForecastMonth) {
    hasManuallySelectedMonth.current = true;
    setMonthMode("forecast_origin");
    setMonthValue(month.forecast_origin);
  }

  function updateMonthMode(mode: MonthSearchMode) {
    monthModeRef.current = mode;
    setMonthMode(mode);
    if (hasManuallySelectedMonth.current || months.state !== "loaded") return;

    const latestMonth = getLatestAvailableMonth(months.data.available_months ?? []);
    if (latestMonth) {
      setMonthValue(
        mode === "forecast_origin"
          ? latestMonth.forecast_origin
          : latestMonth.target_month
      );
    }
  }

  function updateMonthValue(value: string) {
    hasManuallySelectedMonth.current = true;
    setMonthValue(value);
  }

  const maxTargetMonth =
    months.state === "loaded"
      ? months.data.max_precomputed_target_month ?? undefined
      : undefined;
  const numericLatitude = latitude.trim() ? Number(latitude) : null;
  const numericLongitude = longitude.trim() ? Number(longitude) : null;
  const validMapCoordinate =
    numericLatitude !== null &&
    numericLongitude !== null &&
    Number.isFinite(numericLatitude) &&
    Number.isFinite(numericLongitude) &&
    numericLatitude >= -90 &&
    numericLatitude <= 90 &&
    numericLongitude >= -180 &&
    numericLongitude <= 180;

  return (
    <>
      {isIntroOpen && (
        <IntroVideoOverlay
          isClosing={isIntroClosing}
          onClose={closeIntro}
        />
      )}
      <div
        className={`app-shell${isIntroOpen ? " is-intro-covered" : ""}`}
        aria-hidden={isIntroOpen || undefined}
        inert={isIntroOpen}
      >
      <aside className="nav-rail">
        <a className="brand-lockup" href="#explorer" aria-label="HydroLens home">
          <img src="/hydrolens-logo.png" alt="" className="brand-image" />
          <span className="brand-name">HydroLens</span>
          <span className="brand-description">
            GROUNDWATER
            <br />
            INTELLIGENCE PLATFORM
          </span>
        </a>

        <div className="nav-label">Workspace</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          <a className="nav-item is-active" href="#explorer" aria-current="page">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="8" />
              <circle cx="12" cy="12" r="2.5" />
              <path d="M12 2v3M22 12h-3M12 22v-3M2 12h3" />
            </svg>
            <span>Groundwater Explorer</span>
          </a>
          <a className="nav-item" href="#forecast-analytics">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 19V5M4 19h17M8 15l4-4 3 2 5-6" />
              <circle cx="8" cy="15" r="1" />
              <circle cx="12" cy="11" r="1" />
              <circle cx="15" cy="13" r="1" />
              <circle cx="20" cy="7" r="1" />
            </svg>
            <span>Forecast Analytics</span>
          </a>
          <a className="nav-item" href="#spatial-analysis">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 6.5 9 4l6 2.5L20 4v13.5L15 20l-6-2.5L4 20zM9 4v13.5M15 6.5V20" />
            </svg>
            <span>Spatial Analysis</span>
          </a>
          <a className="nav-item" href="#data-about">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="8.5" />
              <path d="M9.8 9a2.3 2.3 0 1 1 3.8 1.7c-1.1.9-1.6 1.2-1.6 2.8M12 17.2h.01" />
            </svg>
            <span>Data / About</span>
          </a>
        </nav>

        <div className="nav-bottom">
          <div
            className={`rail-connection rail-connection-${health.state}`}
            aria-label={`API status: ${health.state.replace("_", " ")}`}
          >
            <span className="connection-indicator" />
            <span>{health.state === "connected" ? "API CONNECTED" : "API STATUS"}</span>
          </div>
          <div className="rail-version">SYNTHETIC DEMO ENVIRONMENT</div>
        </div>
      </aside>

      <main className="workspace">
        <header className="workspace-header">
          <div>
            <p className="eyebrow">GROUNDWATER INTELLIGENCE PLATFORM</p>
            <h1>Groundwater Explorer</h1>
            <p className="header-description">
              Coordinate-based outlook from precomputed station forecasts.
            </p>
          </div>
          <div className="header-actions">
            <button
              ref={introReplayButton}
              type="button"
              className="intro-replay-button"
              onClick={replayIntro}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="m9 6 10 6-10 6z" />
              </svg>
              <span>Introduction Video</span>
            </button>
            <ApiStatusNotice
              status={health}
              apiBaseUrl={API_BASE_URL}
              onRetry={() => void refreshHealth()}
            />
          </div>
        </header>

        {isSyntheticDemo && (
          <aside
            id="data-about"
            className="synthetic-data-banner"
            role="note"
            aria-label="Synthetic data notice"
          >
            <span className="synthetic-mark" aria-hidden="true">
              SYNTHETIC DEMO
            </span>
            <div>
              <strong>Synthetic demonstration data</strong>
              <p>
                Stations and forecasts are generated examples. Values are arbitrary
                index units, not measured or scientifically calibrated groundwater
                levels, and must not guide real-world decisions.
              </p>
            </div>
          </aside>
        )}

        <div className="spatial-workspace">
          <section className="map-panel" id="explorer" aria-labelledby="map-panel-heading">
            <header className="map-panel-header">
              <div>
                <span className="map-status-label">
                  <span className="map-status-dot" />
                  GEOGRAPHIC CONTEXT
                </span>
                <h2 id="map-panel-heading">Coordinate search map</h2>
                <p>Pan and zoom the basemap; the marker represents only your query.</p>
              </div>
              <div className="coordinate-readout">
                <span>WGS84 · SELECTED COORDINATE</span>
                <strong>
                  {validMapCoordinate
                    ? `${numericLatitude.toFixed(5)}, ${numericLongitude.toFixed(5)}`
                    : "No valid coordinate"}
                </strong>
              </div>
            </header>

            <div className="map-stage">
              <ForecastMap
                latitude={validMapCoordinate ? numericLatitude : null}
                longitude={validMapCoordinate ? numericLongitude : null}
                radiusKm={result?.radius_used_km ?? null}
              />
              <div
                className={`map-search-overlay${isSearchOpen ? " is-expanded" : ""}`}
              >
                <button
                  type="button"
                  className="search-overlay-heading"
                  aria-expanded={isSearchOpen}
                  aria-controls="coordinate-search-controls"
                  onClick={() => setIsSearchOpen((open) => !open)}
                >
                  <span className="panel-kicker">Location query</span>
                  <span className="query-coordinate-tag">
                    {isSearchOpen ? "HIDE" : "EDIT SEARCH"}
                  </span>
                </button>
                {isSearchOpen && (
                  <div id="coordinate-search-controls">
                    <CoordinateSearch
                      latitude={latitude}
                      longitude={longitude}
                      monthMode={monthMode}
                      monthValue={monthValue}
                      allowFallback={allowFallback}
                      isLoading={isForecastLoading}
                      availableMonths={
                        months.state === "loaded"
                          ? months.data.available_months ?? []
                          : []
                      }
                      maxTargetMonth={maxTargetMonth}
                      onLatitudeChange={setLatitude}
                      onLongitudeChange={setLongitude}
                      onMonthModeChange={updateMonthMode}
                      onMonthValueChange={updateMonthValue}
                      onAllowFallbackChange={setAllowFallback}
                      onSubmit={(request) => void submitForecast(request)}
                    />
                  </div>
                )}
              </div>
              <div className="map-legend" aria-label="Map legend">
                <span>
                  <i className="legend-coordinate" /> Search coordinate
                </span>
                {result?.radius_used_km != null && (
                  <span>
                    <i className="legend-radius" />
                    {result.radius_used_km} km API search radius
                  </span>
                )}
              </div>
            </div>
            <p className="map-data-note">
              Only the entered search coordinate is plotted. The current API does
              not return monitoring-station coordinates.
            </p>
          </section>

          <aside className="analytics-panel" id="forecast-analytics">
            <div className="analytics-heading">
              <span className="panel-kicker">01 / API forecast response</span>
              <h2>Forecast Analytics</h2>
              <p>One-month outlook for the selected coordinate.</p>
            </div>
            <ForecastSummaryCard
              result={result}
              isLoading={isForecastLoading}
              errorMessage={forecastError}
              syntheticMode={isSyntheticDemo}
            />
            <div className="analytics-divider" />
            <section id="spatial-analysis" className="spatial-analysis">
              <div className="spatial-heading">
                <span className="panel-kicker">02 / Neighborhood context</span>
                <h3>Spatial analysis</h3>
              </div>
              <NeighborMetrics result={result} />
            </section>
          </aside>
        </div>

        <div className="timeline-surface" id="forecast-timeline">
          <AvailableForecastMonths
            monthsState={months}
            selectedMonthMode={monthMode}
            selectedMonthValue={monthValue}
            onRetry={() => void refreshMonths()}
            onSelectMonth={selectMonth}
          />
        </div>

        <LimitationsNotice syntheticMode={isSyntheticDemo} />

        <footer className="site-footer">
          <span>HydroLens · Groundwater Intelligence Platform</span>
          <span>
            Forecast API <code>{API_BASE_URL}</code>
          </span>
        </footer>
      </main>
      </div>
    </>
  );
}
