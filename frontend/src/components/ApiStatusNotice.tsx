import type { HealthResponse } from "../types/api";

export type BackendHealthState =
  | { state: "loading" }
  | { state: "connected"; health: HealthResponse }
  | { state: "database_unavailable"; message: string }
  | { state: "unreachable"; message: string };

interface ApiStatusNoticeProps {
  status: BackendHealthState;
  apiBaseUrl: string;
  onRetry: () => void;
}

export function ApiStatusNotice({
  status,
  apiBaseUrl,
  onRetry,
}: ApiStatusNoticeProps) {
  if (status.state === "loading") {
    return (
      <div className="status-banner status-loading" role="status" aria-live="polite">
        <span className="status-dot" aria-hidden="true" />
        <span>Checking HydroLens API health at {apiBaseUrl}...</span>
      </div>
    );
  }

  if (status.state === "connected") {
    return (
      <div className="status-banner status-connected" role="status" aria-live="polite">
        <span className="status-dot" aria-hidden="true" />
        <span>
          Connected to HydroLens API ({apiBaseUrl}) — Database:{" "}
          <strong>{status.health.database}</strong>
        </span>
      </div>
    );
  }

  if (status.state === "database_unavailable") {
    return (
      <div className="status-banner status-error" role="alert">
        <div className="status-text">
          <strong>Database unavailable:</strong> {status.message}
        </div>
        <button type="button" className="btn-secondary" onClick={onRetry}>
          Retry health check
        </button>
      </div>
    );
  }

  return (
    <div className="status-banner status-error" role="alert">
      <div className="status-text">
        <strong>Backend unreachable:</strong> {status.message}
      </div>
      <button type="button" className="btn-secondary" onClick={onRetry}>
        Retry connection
      </button>
    </div>
  );
}
