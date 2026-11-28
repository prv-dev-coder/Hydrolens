import type { CoordinateForecastResponse } from "../types/api";

interface NeighborMetricsProps {
  result: CoordinateForecastResponse | null;
}

function formatNumber(val: number | null, suffix = ""): string {
  if (val === null || Number.isNaN(val)) {
    return "Unavailable";
  }
  return `${val.toFixed(2)}${suffix}`;
}

export function NeighborMetrics({ result }: NeighborMetricsProps) {
  return (
    <section aria-labelledby="neighbor-metrics-heading">
      <h2 id="neighbor-metrics-heading" className="section-heading">Neighbor &amp; Spatial Metrics</h2>
      {!result ? (
        <p className="empty-state">
          Spatial neighbor metrics will appear here after a forecast query.
        </p>
      ) : (
        <>
          <dl className="metrics-grid">
            <div className="metric-item">
              <dt>Neighbors used</dt>
              <dd>{result.n_neighbors_used}</dd>
            </div>
            <div className="metric-item">
              <dt>Nearest neighbor</dt>
              <dd>{formatNumber(result.nearest_neighbor_km, " km")}</dd>
            </div>
            <div className="metric-item">
              <dt>Farthest neighbor</dt>
              <dd>{formatNumber(result.farthest_neighbor_km, " km")}</dd>
            </div>
            <div className="metric-item">
              <dt>Neighbor disagreement (spread SD)</dt>
              <dd>{formatNumber(result.neighbor_disagreement_std)}</dd>
            </div>
            <div className="metric-item">
              <dt>Search radius used</dt>
              <dd>{formatNumber(result.radius_used_km, " km")}</dd>
            </div>
            <div className="metric-item">
              <dt>20 km fallback activated</dt>
              <dd>{result.fallback_activated ? "Yes" : "No"}</dd>
            </div>
          </dl>
          <p className="muted-note">
            Neighbor disagreement is a spatial spread statistic across nearby
            station forecasts, not a calibrated confidence interval.
          </p>
        </>
      )}
    </section>
  );
}
