import type { CoordinateForecastResponse } from "../types/api";

interface ForecastSummaryCardProps {
  result: CoordinateForecastResponse | null;
  isLoading: boolean;
  errorMessage: string | null;
  syntheticMode: boolean;
}

function getTierMeta(tier: string): { className: string; symbol: string; label: string } {
  switch (tier) {
    case "High":
      return { className: "tier-high", symbol: "●", label: "High" };
    case "Medium":
      return { className: "tier-medium", symbol: "◐", label: "Medium" };
    case "Low":
      return { className: "tier-low", symbol: "△", label: "Low" };
    default:
      return {
        className: "tier-insufficient",
        symbol: "○",
        label: tier || "Insufficient Data",
      };
  }
}

export function ForecastSummaryCard({
  result,
  isLoading,
  errorMessage,
  syntheticMode,
}: ForecastSummaryCardProps) {
  return (
    <section aria-labelledby="forecast-summary-heading">
      <h2 id="forecast-summary-heading" className="section-heading">Forecast Summary</h2>

      {isLoading && (
        <div className="loading-state" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Requesting spatial groundwater estimate...</span>
        </div>
      )}

      {!isLoading && errorMessage && (
        <div className="error-panel" role="alert">
          <strong>Request could not be completed</strong>
          <p>{errorMessage}</p>
        </div>
      )}

      {!isLoading && !errorMessage && !result && (
        <p className="empty-state">
          Enter a coordinate and an available month, then select Search to request
          a regional groundwater estimate.
        </p>
      )}

      {!isLoading && !errorMessage && result && (
        <div className="summary-content">
          {result.status === "insufficient_nearby_data" ? (
            <div className="insufficient-panel" role="status">
              <div className="tier-row">
                <span className="tier-badge tier-insufficient">
                  <span aria-hidden="true">○</span> Reliability: Insufficient Data
                </span>
              </div>
              <p className="insufficient-title">
                Insufficient nearby station data for this coordinate and month.
              </p>
              <p className="muted-note">
                Enabling the 20 km fallback option expands the search radius from
                10 km to 20 km and can produce a Low reliability estimate when at
                least 3 stations are within 20 km.
              </p>
            </div>
          ) : (
            <>
              <div className="estimate-hero">
                <div>
                  <div className="estimate-label">
                    {syntheticMode ? "Synthetic Groundwater Index" : "Estimated Groundwater Value"}
                  </div>
                  <div className="estimate-value">
                    {result.estimated_groundwater_value !== null
                      ? result.estimated_groundwater_value.toFixed(2)
                      : "Unavailable"}
                  </div>
                  <div className="estimate-units">
                    {syntheticMode
                      ? "Synthetic arbitrary index units—not measured"
                      : result.units}
                  </div>
                </div>
                <div className="tier-box">
                  {(() => {
                    const tier = getTierMeta(result.reliability_tier);
                    return (
                      <span className={`tier-badge ${tier.className}`}>
                        <span aria-hidden="true">{tier.symbol}</span> Reliability:{" "}
                        {tier.label}
                      </span>
                    );
                  })()}
                  <p className="heuristic-note">
                    Heuristic indicator, not a probability.
                  </p>
                </div>
              </div>
            </>
          )}

          <dl className="period-meta">
            <div>
              <dt>Forecast origin</dt>
              <dd>{result.forecast_origin ?? "Unavailable"}</dd>
            </div>
            <div>
              <dt>Target month</dt>
              <dd>{result.target_month ?? "Unavailable"}</dd>
            </div>
          </dl>

          {result.limitations && (
            <p className="api-limitations" role="note">
              <strong>API notice:</strong>{" "}
              {syntheticMode
                ? "Synthetic values are arbitrary and uncalibrated; the spatial indicators do not support real-world decisions."
                : result.limitations}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
