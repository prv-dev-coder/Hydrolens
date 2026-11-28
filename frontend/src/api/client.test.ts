import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchHealth, getApiBaseUrl, postCoordinateForecast } from "./client";

describe("API client", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it("uses the configured API base URL without trailing slashes", () => {
    vi.stubEnv("VITE_API_BASE_URL", "https://api.example.test///");
    expect(getApiBaseUrl()).toBe("https://api.example.test");
  });

  it("does not report a degraded health response as a successful connection", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            status: "degraded",
            database: "unavailable",
            units: "unverified source units",
            max_precomputed_target_month: "2024-12",
          }),
          { status: 503, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    await expect(fetchHealth("http://localhost:8000")).rejects.toMatchObject({
      kind: "database_unavailable",
      httpStatus: 503,
    });
  });

  it("sends only the configured request fields and preserves the HTTP 200 result", async () => {
    const response = {
      status: "insufficient_nearby_data",
      estimated_groundwater_value: null,
      units: "unverified source units",
      forecast_origin: "2023-05",
      target_month: "2023-06",
      reliability_tier: "Insufficient Data",
      n_neighbors_used: 2,
      nearest_neighbor_km: 2,
      farthest_neighbor_km: 4,
      neighbor_disagreement_std: null,
      radius_used_km: 10,
      fallback_activated: false,
      limitations: "Insufficient nearby data.",
    };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(response), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);
    const request = {
      latitude: 12.9716,
      longitude: 77.5946,
      target_month: "2023-06",
      allow_fallback: false,
    };

    await expect(postCoordinateForecast(request, "http://localhost:8000")).resolves.toEqual(
      response
    );
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/forecast/coordinate",
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(request),
      })
    );
  });

  it("explains unavailable months and preserves the API's precomputed-horizon limitation", async () => {
    const limitations =
      "Requested target_month 2025-02 is beyond the precomputed horizon (ends at 2024-12). Newer forecasts require refreshed data.";
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            status: "no_forecast_for_month",
            estimated_groundwater_value: null,
            units: "unverified source units",
            forecast_origin: "2025-01",
            target_month: "2025-02",
            reliability_tier: "Insufficient Data",
            n_neighbors_used: 0,
            nearest_neighbor_km: null,
            farthest_neighbor_km: null,
            neighbor_disagreement_std: null,
            radius_used_km: null,
            fallback_activated: false,
            limitations,
          }),
          { status: 404, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    await expect(
      postCoordinateForecast(
        {
          latitude: 12.9716,
          longitude: 77.5946,
          target_month: "2025-02",
          allow_fallback: false,
        },
        "http://localhost:8000"
      )
    ).rejects.toMatchObject({
      kind: "no_forecast_for_month",
      message: `No forecast is available for this month. ${limitations}`,
    });
  });
});
