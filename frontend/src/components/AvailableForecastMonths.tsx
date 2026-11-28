import { useEffect, useRef } from "react";
import type {
  AvailableForecastMonth,
  ForecastMonthsResponse,
  MonthSearchMode,
} from "../types/api";

export type MonthsLoadState =
  | { state: "loading" }
  | { state: "loaded"; data: ForecastMonthsResponse }
  | { state: "error"; message: string };

interface AvailableForecastMonthsProps {
  monthsState: MonthsLoadState;
  selectedMonthMode: MonthSearchMode;
  selectedMonthValue: string;
  onRetry: () => void;
  onSelectMonth: (month: AvailableForecastMonth) => void;
}

export function AvailableForecastMonths({
  monthsState,
  selectedMonthMode,
  selectedMonthValue,
  onRetry,
  onSelectMonth,
}: AvailableForecastMonthsProps) {
  const timeline = useRef<HTMLDivElement>(null);
  const selectedPoint = useRef<HTMLButtonElement>(null);
  const availableMonths =
    monthsState.state === "loaded" ? monthsState.data.available_months ?? [] : [];

  useEffect(() => {
    if (!timeline.current || !selectedPoint.current) return;
    timeline.current.scrollLeft = Math.max(
      0,
      selectedPoint.current.offsetLeft - timeline.current.clientWidth * 0.65
    );
  }, [monthsState, selectedMonthMode, selectedMonthValue]);

  return (
    <section className="forecast-timeline" aria-labelledby="months-heading">
      <div className="timeline-heading">
        <div>
          <span className="panel-kicker">Forecast horizon</span>
          <h2 id="months-heading">Available monthly forecasts</h2>
        </div>
        {monthsState.state === "loaded" && (
          <div className="timeline-horizon">
            <span>Latest target</span>
            <strong>
              {monthsState.data.max_precomputed_target_month ?? "Unavailable"}
            </strong>
          </div>
        )}
      </div>

      {monthsState.state === "loading" && (
        <div className="loading-state timeline-state" role="status">
          <span className="spinner" aria-hidden="true" />
          <span>Loading available months from HydroLens API...</span>
        </div>
      )}

      {monthsState.state === "error" && (
        <div className="timeline-error" role="alert">
          <span>{monthsState.message}</span>
          <button type="button" className="btn-secondary" onClick={onRetry}>
            Retry
          </button>
        </div>
      )}

      {monthsState.state === "loaded" && (
        <>
          {monthsState.data.horizon_note && (
            <p className="timeline-note">{monthsState.data.horizon_note}</p>
          )}
          {availableMonths.length === 0 ? (
            <p className="empty-state">
              No prepared forecast months are currently stored in the database.
            </p>
          ) : (
            <div
              ref={timeline}
              className="timeline-scroll"
              aria-label="Available forecast months"
            >
              <div className="timeline-points">
                {availableMonths.map((month) => {
                  const value =
                    selectedMonthMode === "forecast_origin"
                      ? month.forecast_origin
                      : month.target_month;
                  const selected = value === selectedMonthValue;
                  return (
                    <button
                      ref={selected ? selectedPoint : null}
                      key={`${month.forecast_origin}-${month.target_month}`}
                      type="button"
                      className={`timeline-point${selected ? " is-selected" : ""}`}
                      aria-pressed={selected}
                      aria-label={`Select forecast origin ${month.forecast_origin} for target ${month.target_month}; ${month.station_count} stations`}
                      onClick={() => onSelectMonth(month)}
                    >
                      <span className="timeline-origin">{month.forecast_origin}</span>
                      <span className="timeline-node" aria-hidden="true" />
                      <span className="timeline-target">
                        Target <strong>{month.target_month}</strong>
                      </span>
                      <span className="timeline-count">
                        {month.station_count} stations
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          <p className="timeline-footnote">
            Select a stored month to update the query. No historical measurements
            or intermediate forecast values are shown.
          </p>
        </>
      )}
    </section>
  );
}
