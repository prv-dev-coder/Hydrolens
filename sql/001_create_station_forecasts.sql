-- Phase 4 MySQL Schema for HydroLens Prepared Station Forecasts
-- Units remain 'unverified source units' (never labelled mbgl).

CREATE TABLE IF NOT EXISTS station_forecasts (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_code VARCHAR(32) NOT NULL,
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    forecast_origin CHAR(7) NOT NULL COMMENT 'YYYY-MM forecast origin month',
    target_month CHAR(7) NOT NULL COMMENT 'YYYY-MM target month (origin + 1 month)',
    predicted_groundwater_value DOUBLE NOT NULL COMMENT 'Unverified source units',
    units VARCHAR(64) NOT NULL DEFAULT 'unverified source units',
    model_name VARCHAR(64) NOT NULL DEFAULT 'ridge_alpha_10',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_station_origin (station_code, forecast_origin),
    INDEX idx_forecast_origin (forecast_origin),
    INDEX idx_target_month (target_month)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
