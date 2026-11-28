import { useState, type FormEvent } from "react";
import type {
  AvailableForecastMonth,
  CoordinateForecastRequest,
  MonthSearchMode,
} from "../types/api";

const YYYY_MM_REGEX = /^\d{4}-(0[1-9]|1[0-2])$/;

interface CoordinateSearchProps {
  latitude: string;
  longitude: string;
  monthMode: MonthSearchMode;
  monthValue: string;
  allowFallback: boolean;
  isLoading: boolean;
  availableMonths: AvailableForecastMonth[];
  maxTargetMonth?: string;
  onLatitudeChange: (val: string) => void;
  onLongitudeChange: (val: string) => void;
  onMonthModeChange: (mode: MonthSearchMode) => void;
  onMonthValueChange: (val: string) => void;
  onAllowFallbackChange: (val: boolean) => void;
  onSubmit: (payload: CoordinateForecastRequest) => void;
}

export interface SearchValidationErrors {
  latitude?: string;
  longitude?: string;
  monthValue?: string;
}

export function validateSearchInputs(
  latRaw: string,
  lonRaw: string,
  monthValue: string
): { valid: boolean; errors: SearchValidationErrors; lat?: number; lon?: number } {
  const errors: SearchValidationErrors = {};
  const trimmedLat = latRaw.trim();
  const trimmedLon = lonRaw.trim();
  const trimmedMonth = monthValue.trim();

  const lat = Number(trimmedLat);
  if (trimmedLat.length === 0 || !Number.isFinite(lat) || lat < -90 || lat > 90) {
    errors.latitude = "Enter a finite latitude between -90 and 90.";
  }

  const lon = Number(trimmedLon);
  if (trimmedLon.length === 0 || !Number.isFinite(lon) || lon < -180 || lon > 180) {
    errors.longitude = "Enter a finite longitude between -180 and 180.";
  }

  if (!YYYY_MM_REGEX.test(trimmedMonth)) {
    errors.monthValue = "Enter a valid month in YYYY-MM format.";
  }

  const valid = Object.keys(errors).length === 0;
  return valid ? { valid: true, errors, lat, lon } : { valid: false, errors };
}

export function CoordinateSearch({
  latitude,
  longitude,
  monthMode,
  monthValue,
  allowFallback,
  isLoading,
  availableMonths,
  maxTargetMonth,
  onLatitudeChange,
  onLongitudeChange,
  onMonthModeChange,
  onMonthValueChange,
  onAllowFallbackChange,
  onSubmit,
}: CoordinateSearchProps) {
  const [errors, setErrors] = useState<SearchValidationErrors>({});

  const monthOptions = availableMonths.map((m) =>
    monthMode === "forecast_origin" ? m.forecast_origin : m.target_month
  );

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (isLoading) return;

    const check = validateSearchInputs(latitude, longitude, monthValue);
    setErrors(check.errors);
    if (!check.valid || check.lat === undefined || check.lon === undefined) {
      return;
    }

    const trimmedMonth = monthValue.trim();
    const payload: CoordinateForecastRequest = {
      latitude: check.lat,
      longitude: check.lon,
      allow_fallback: allowFallback,
      ...(monthMode === "forecast_origin"
        ? { forecast_origin: trimmedMonth }
        : { target_month: trimmedMonth }),
    };
    onSubmit(payload);
  };

  const showHorizonHint =
    monthMode === "target_month" &&
    maxTargetMonth &&
    YYYY_MM_REGEX.test(monthValue.trim()) &&
    monthValue.trim() > maxTargetMonth;

  return (
    <section aria-labelledby="search-heading">
      <h2 id="search-heading" className="section-heading">Coordinate Search</h2>
      <form onSubmit={handleSubmit} noValidate>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="latitude-input">Latitude (WGS84)</label>
            <input
              id="latitude-input"
              name="latitude"
              type="text"
              inputMode="decimal"
              placeholder="e.g. 12.9716"
              value={latitude}
              onChange={(e) => onLatitudeChange(e.target.value)}
              aria-invalid={Boolean(errors.latitude)}
              aria-describedby={errors.latitude ? "latitude-error" : undefined}
            />
            {errors.latitude && (
              <p id="latitude-error" className="field-error" role="alert">
                {errors.latitude}
              </p>
            )}
          </div>

          <div className="form-field">
            <label htmlFor="longitude-input">Longitude (WGS84)</label>
            <input
              id="longitude-input"
              name="longitude"
              type="text"
              inputMode="decimal"
              placeholder="e.g. 77.5946"
              value={longitude}
              onChange={(e) => onLongitudeChange(e.target.value)}
              aria-invalid={Boolean(errors.longitude)}
              aria-describedby={errors.longitude ? "longitude-error" : undefined}
            />
            {errors.longitude && (
              <p id="longitude-error" className="field-error" role="alert">
                {errors.longitude}
              </p>
            )}
          </div>
        </div>

        <fieldset className="mode-fieldset">
          <legend>Month selection mode</legend>
          <div className="radio-row">
            <label className="radio-label">
              <input
                type="radio"
                name="monthMode"
                value="forecast_origin"
                checked={monthMode === "forecast_origin"}
                onChange={() => onMonthModeChange("forecast_origin")}
              />
              Forecast origin
            </label>
            <label className="radio-label">
              <input
                type="radio"
                name="monthMode"
                value="target_month"
                checked={monthMode === "target_month"}
                onChange={() => onMonthModeChange("target_month")}
              />
              Target month
            </label>
          </div>
        </fieldset>

        <div className="form-field">
          <label htmlFor="month-input">
            {monthMode === "forecast_origin"
              ? "Forecast origin (YYYY-MM)"
              : "Target month (YYYY-MM)"}
          </label>
          <input
            id="month-input"
            name="monthValue"
            type="text"
            list="available-month-options"
            placeholder="YYYY-MM"
            value={monthValue}
            onChange={(e) => onMonthValueChange(e.target.value)}
            aria-invalid={Boolean(errors.monthValue)}
            aria-describedby={errors.monthValue ? "month-error" : undefined}
          />
          <datalist id="available-month-options">
            {monthOptions.map((m) => (
              <option key={m} value={m} />
            ))}
          </datalist>
          {errors.monthValue && (
            <p id="month-error" className="field-error" role="alert">
              {errors.monthValue}
            </p>
          )}
          {showHorizonHint && (
            <p className="field-warning" role="note">
              Selected target month is beyond the API&apos;s maximum available
              target month ({maxTargetMonth}) and is unavailable.
            </p>
          )}
        </div>

        <div className="checkbox-field">
          <label className="checkbox-label">
            <input
              id="allow-fallback-input"
              type="checkbox"
              checked={allowFallback}
              onChange={(e) => onAllowFallbackChange(e.target.checked)}
            />
            <span>
              Allow 20 km fallback (disabled by default; expands search from 10 km to 20 km and forces Low reliability)
            </span>
          </label>
        </div>

        <button
          type="submit"
          className="btn-primary"
          disabled={isLoading}
          aria-busy={isLoading}
        >
          {isLoading ? "Searching..." : "Search"}
        </button>
      </form>
    </section>
  );
}
