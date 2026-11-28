import type {
  ApiClientError,
  CoordinateForecastRequest,
  CoordinateForecastResponse,
  ForecastMonthsResponse,
  HealthResponse,
} from "../types/api";

const DEFAULT_TIMEOUT_MS = 10_000;

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  const base =
    typeof configured === "string" && configured.trim().length > 0
      ? configured.trim()
      : "http://127.0.0.1:8000";
  return base.replace(/\/+$/, "");
}

export function isApiClientError(err: unknown): err is ApiClientError {
  return (
    typeof err === "object" &&
    err !== null &&
    "kind" in err &&
    "message" in err
  );
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...init,
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      const timeoutErr: ApiClientError = {
        kind: "timeout",
        message:
          "HydroLens API request timed out. Check the configured backend URL and try again.",
      };
      throw timeoutErr;
    }
    const netErr: ApiClientError = {
      kind: "network_error",
      message:
        "HydroLens API could not be reached. Check the configured backend URL and try again.",
    };
    throw netErr;
  } finally {
    window.clearTimeout(timer);
  }
}

async function parseJsonSafe<T>(res: Response): Promise<T | null> {
  try {
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export async function fetchHealth(
  baseUrl: string = getApiBaseUrl(),
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<{ httpStatus: number; data: HealthResponse }> {
  const res = await fetchWithTimeout(`${baseUrl}/health`, { method: "GET" }, timeoutMs);
  const data = await parseJsonSafe<HealthResponse>(res);
  if (!data) {
    const err: ApiClientError = {
      kind: "network_error",
      httpStatus: res.status,
      message:
        "HydroLens API returned an invalid response. Check the configured backend URL and try again.",
    };
    throw err;
  }

  if (res.status === 503 || data.status === "degraded") {
    const err: ApiClientError = {
      kind: "database_unavailable",
      httpStatus: res.status,
      message:
        "Forecast service is temporarily unavailable because its database could not be queried.",
    };
    throw err;
  }

  if (res.status !== 200 || data.status !== "ok") {
    const err: ApiClientError = {
      kind: "network_error",
      httpStatus: res.status,
      message: "HydroLens API returned an unexpected health response.",
    };
    throw err;
  }

  return { httpStatus: res.status, data };
}

export async function fetchForecastMonths(
  baseUrl: string = getApiBaseUrl(),
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<ForecastMonthsResponse> {
  const res = await fetchWithTimeout(
    `${baseUrl}/forecast/months`,
    { method: "GET" },
    timeoutMs
  );
  const data = await parseJsonSafe<ForecastMonthsResponse>(res);
  if (!data) {
    const err: ApiClientError = {
      kind: "network_error",
      httpStatus: res.status,
      message:
        "HydroLens API could not be reached. Check the configured backend URL and try again.",
    };
    throw err;
  }
  if (res.status === 503 || data.status === "database_unavailable") {
    const err: ApiClientError = {
      kind: "database_unavailable",
      httpStatus: res.status,
      message:
        "Forecast service is temporarily unavailable because its database could not be queried.",
    };
    throw err;
  }
  if (!res.ok) {
    const err: ApiClientError = {
      kind: "network_error",
      httpStatus: res.status,
      message:
        "HydroLens API returned an unexpected error while loading available months.",
    };
    throw err;
  }
  return data;
}

export async function postCoordinateForecast(
  payload: CoordinateForecastRequest,
  baseUrl: string = getApiBaseUrl(),
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<CoordinateForecastResponse> {
  const res = await fetchWithTimeout(
    `${baseUrl}/forecast/coordinate`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    },
    timeoutMs
  );

  const data = await parseJsonSafe<CoordinateForecastResponse>(res);
  if (!data) {
    const err: ApiClientError = {
      kind: "network_error",
      httpStatus: res.status,
      message:
        "HydroLens API returned an invalid response. Check the configured backend URL and try again.",
    };
    throw err;
  }

  // Note: insufficient_nearby_data returns HTTP 200 per the HydroLens API contract.
  if (res.status === 200) {
    return data;
  }

  if (res.status === 400) {
    const err: ApiClientError = {
      kind: "invalid_input",
      httpStatus: 400,
      message: data.limitations || "Invalid coordinate or month input.",
      payload: data,
    };
    throw err;
  }

  if (res.status === 404) {
    const message = data.limitations?.includes("beyond the precomputed horizon")
      ? `No forecast is available for this month. ${data.limitations}`
      : "No forecast is available for this month.";
    const err: ApiClientError = {
      kind: "no_forecast_for_month",
      httpStatus: 404,
      message,
      payload: data,
    };
    throw err;
  }

  if (res.status === 503 || data.status === "database_unavailable") {
    const err: ApiClientError = {
      kind: "database_unavailable",
      httpStatus: res.status,
      message:
        "Forecast service is temporarily unavailable because its database could not be queried.",
      payload: data,
    };
    throw err;
  }

  const err: ApiClientError = {
    kind: "network_error",
    httpStatus: res.status,
    message:
      "HydroLens API returned an unexpected error. Please try again.",
    payload: data,
  };
  throw err;
}
