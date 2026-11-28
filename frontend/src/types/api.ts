export type ReliabilityTier = "High" | "Medium" | "Low" | "Insufficient Data";

export type MonthSearchMode = "forecast_origin" | "target_month";

export interface HealthResponse {
  status: "ok" | "degraded";
  database: string;
  units: string;
  max_precomputed_target_month: string;
}

export interface AvailableForecastMonth {
  forecast_origin: string;
  target_month: string;
  station_count: number;
}

export interface ForecastMonthsResponse {
  status: "ok" | "database_unavailable";
  available_months?: AvailableForecastMonth[];
  max_precomputed_target_month?: string;
  units: string;
  horizon_note?: string;
  detail?: string;
}

export interface CoordinateForecastRequest {
  latitude: number;
  longitude: number;
  forecast_origin?: string;
  target_month?: string;
  allow_fallback: boolean;
}

export interface CoordinateForecastResponse {
  status:
    | "ok"
    | "invalid_input"
    | "no_forecast_for_month"
    | "insufficient_nearby_data"
    | "database_unavailable";
  estimated_groundwater_value: number | null;
  units: string;
  forecast_origin: string | null;
  target_month: string | null;
  reliability_tier: ReliabilityTier | string;
  n_neighbors_used: number;
  nearest_neighbor_km: number | null;
  farthest_neighbor_km: number | null;
  neighbor_disagreement_std: number | null;
  radius_used_km: number | null;
  fallback_activated: boolean;
  limitations: string;
  detail?: string;
}

export type ApiErrorKind =
  | "invalid_input"
  | "no_forecast_for_month"
  | "database_unavailable"
  | "network_error"
  | "timeout";

export interface ApiClientError {
  kind: ApiErrorKind;
  httpStatus?: number;
  message: string;
  payload?: CoordinateForecastResponse;
}
