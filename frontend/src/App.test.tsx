import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import {
  INTRO_SESSION_KEY,
  shouldShowIntroOnLoad,
} from "./components/IntroVideoOverlay";
import type {
  CoordinateForecastResponse,
  ForecastMonthsResponse,
  HealthResponse,
} from "./types/api";

const api = vi.hoisted(() => ({
  fetchHealth: vi.fn(),
  fetchForecastMonths: vi.fn(),
  getApiBaseUrl: vi.fn(() => "http://localhost:8000"),
  isApiClientError: vi.fn((error: unknown) => {
    return typeof error === "object" && error !== null && "kind" in error && "message" in error;
  }),
  postCoordinateForecast: vi.fn(),
}));

vi.mock("./api/client", () => api);

const healthResponse: HealthResponse = {
  status: "ok",
  database: "connected",
  units: "unverified source units",
  max_precomputed_target_month: "2024-12",
};

const monthsResponse: ForecastMonthsResponse = {
  status: "ok",
  available_months: [
    { forecast_origin: "2023-05", target_month: "2023-06", station_count: 5 },
  ],
  max_precomputed_target_month: "2024-12",
  units: "unverified source units",
  horizon_note: "Actual prepared forecast horizon.",
};

const latestMonthsResponse: ForecastMonthsResponse = {
  ...monthsResponse,
  available_months: [
    { forecast_origin: "2025-01", target_month: "2025-02", station_count: 49 },
    { forecast_origin: "2026-11", target_month: "2026-12", station_count: 49 },
    { forecast_origin: "2027-01", target_month: "2027-03", station_count: 49 },
    { forecast_origin: "2027-12", target_month: "2028-01", station_count: 0 },
  ],
};

const forecastResponse: CoordinateForecastResponse = {
  status: "ok",
  estimated_groundwater_value: 23.5,
  units: "unverified source units",
  forecast_origin: "2023-05",
  target_month: "2023-06",
  reliability_tier: "High",
  n_neighbors_used: 5,
  nearest_neighbor_km: 1,
  farthest_neighbor_km: 3,
  neighbor_disagreement_std: 1.5,
  radius_used_km: 10,
  fallback_activated: false,
  limitations: "Regional neighborhood indicator only.",
};

describe("HydroLens dashboard", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    window.sessionStorage.setItem(INTRO_SESSION_KEY, "true");
    api.fetchHealth.mockResolvedValue({ httpStatus: 200, data: healthResponse });
    api.fetchForecastMonths.mockResolvedValue(monthsResponse);
    api.postCoordinateForecast.mockResolvedValue(forecastResponse);
  });

  it("loads real month data and submits the API's coordinate request shape with fallback off", async () => {
    render(<App />);

    expect(await screen.findByText(/Connected to HydroLens API/)).toBeInTheDocument();
    expect(await screen.findByText("Actual prepared forecast horizon.")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Latitude (WGS84)"), {
      target: { value: "12.9716" },
    });
    fireEvent.change(screen.getByLabelText("Longitude (WGS84)"), {
      target: { value: "77.5946" },
    });
    fireEvent.change(screen.getByLabelText("Forecast origin (YYYY-MM)"), {
      target: { value: "2023-05" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => {
      expect(api.postCoordinateForecast).toHaveBeenCalledWith(
        {
          latitude: 12.9716,
          longitude: 77.5946,
          allow_fallback: false,
          forecast_origin: "2023-05",
        },
        "http://localhost:8000"
      );
    });
    expect(await screen.findByText("23.50")).toBeInTheDocument();
    expect(screen.getByText("Reliability: High")).toBeInTheDocument();
    expect(screen.getAllByText("2023-06")).toHaveLength(2);
    expect(screen.getByLabelText(/Map showing Search coordinate/)).toBeInTheDocument();
    expect(screen.getByText(/Only the entered search coordinate is plotted/)).toBeInTheDocument();
  });

  it("defaults to the latest valid API month and the verified synthetic demo coordinate", async () => {
    vi.stubEnv("VITE_DATA_MODE", "synthetic");
    api.fetchForecastMonths.mockResolvedValue(latestMonthsResponse);
    api.postCoordinateForecast.mockResolvedValue({
      ...forecastResponse,
      estimated_groundwater_value: 24.5907,
      units: "synthetic arbitrary index units",
      forecast_origin: "2026-11",
      target_month: "2026-12",
    });

    render(<App />);

    expect(await screen.findByRole("note", { name: "Synthetic data notice" })).toBeInTheDocument();
    expect(await screen.findByLabelText("Forecast origin (YYYY-MM)")).toHaveValue("2026-11");
    await waitFor(() => {
      expect(api.postCoordinateForecast).toHaveBeenCalledWith(
        {
          latitude: 12.9686630622,
          longitude: 77.5894037082,
          allow_fallback: false,
          forecast_origin: "2026-11",
        },
        "http://localhost:8000"
      );
    });
    expect(await screen.findByText("Synthetic arbitrary index units—not measured")).toBeInTheDocument();
    expect(
      within(screen.getByRole("region", { name: "Forecast Summary" })).getByText("2026-12")
    ).toBeInTheDocument();
    expect(
      screen.getByLabelText(
        "Map showing Search coordinate at latitude 12.9687, longitude 77.5894"
      )
    ).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Forecast origin (YYYY-MM)"), {
      target: { value: "2025-01" },
    });
    expect(screen.getByLabelText("Forecast origin (YYYY-MM)")).toHaveValue("2025-01");
  });

  it("preserves a manually entered month while available months are loading", async () => {
    let resolveMonths!: (response: ForecastMonthsResponse) => void;
    api.fetchForecastMonths.mockImplementation(
      () =>
        new Promise<ForecastMonthsResponse>((resolve) => {
          resolveMonths = resolve;
        })
    );

    render(<App />);
    fireEvent.change(screen.getByLabelText("Forecast origin (YYYY-MM)"), {
      target: { value: "2025-01" },
    });
    await act(async () => {
      resolveMonths(latestMonthsResponse);
    });

    expect(screen.getByLabelText("Forecast origin (YYYY-MM)")).toHaveValue("2025-01");
    await waitFor(() => {
      expect(api.postCoordinateForecast).toHaveBeenCalledWith(
        {
          latitude: 12.9686630622,
          longitude: 77.5894037082,
          allow_fallback: false,
          forecast_origin: "2025-01",
        },
        "http://localhost:8000"
      );
    });
  });

  it("uses a selected stored timeline month in the coordinate search", async () => {
    api.fetchForecastMonths.mockResolvedValue(latestMonthsResponse);
    render(<App />);

    await screen.findByText("23.50");
    const initialRequestCount = api.postCoordinateForecast.mock.calls.length;
    fireEvent.click(
      screen.getByRole("button", {
        name: "Select forecast origin 2025-01 for target 2025-02; 49 stations",
      })
    );

    expect(screen.getByLabelText("Forecast origin (YYYY-MM)")).toHaveValue("2025-01");
    expect(api.postCoordinateForecast).toHaveBeenCalledTimes(initialRequestCount);

    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    await waitFor(() => {
      expect(api.postCoordinateForecast).toHaveBeenLastCalledWith(
        {
          latitude: 12.9686630622,
          longitude: 77.5894037082,
          allow_fallback: false,
          forecast_origin: "2025-01",
        },
        "http://localhost:8000"
      );
    });
  });

  it("shows loading failures without inventing months or presenting stale forecast values", async () => {
    api.fetchForecastMonths.mockRejectedValue({
      kind: "network_error",
      message: "HydroLens API could not be reached.",
    });
    api.postCoordinateForecast.mockRejectedValue({
      kind: "no_forecast_for_month",
      message: "No forecast is available for this month.",
    });

    render(<App />);
    expect(await screen.findByText("HydroLens API could not be reached.")).toBeInTheDocument();
    expect(screen.queryByText("2023-05")).not.toBeInTheDocument();
    expect(screen.getByText(/Enter a coordinate and an available month/)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Latitude (WGS84)"), {
      target: { value: "12.9716" },
    });
    fireEvent.change(screen.getByLabelText("Longitude (WGS84)"), {
      target: { value: "77.5946" },
    });
    fireEvent.change(screen.getByLabelText("Forecast origin (YYYY-MM)"), {
      target: { value: "2023-05" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(
      await screen.findByText("No forecast is available for this month.")
    ).toBeInTheDocument();
    expect(screen.queryByText("23.50")).not.toBeInTheDocument();
  });

  it("marks degraded health as unavailable rather than connected", async () => {
    api.fetchHealth.mockRejectedValue({
      kind: "database_unavailable",
      message: "Forecast service is temporarily unavailable because its database could not be queried.",
    });
    render(<App />);
    const banner = await screen.findByRole("alert");
    expect(within(banner).getByText(/Database unavailable:/)).toBeInTheDocument();
    expect(screen.queryByText(/Connected to HydroLens API/)).not.toBeInTheDocument();
  });

  it("prominently labels synthetic demo data and its arbitrary units", async () => {
    vi.stubEnv("VITE_DATA_MODE", "synthetic");
    render(<App />);

    expect(await screen.findByRole("note", { name: "Synthetic data notice" })).toHaveTextContent(
      "SYNTHETIC DEMO"
    );
    expect(screen.getByText(/not measured or scientifically calibrated/i)).toBeInTheDocument();
    expect(
      screen.getByText(/arbitrary synthetic index units, not measurements/i)
    ).toBeInTheDocument();
    expect(screen.queryByText("Units are unverified source units (never labelled mbgl).")).toBeNull();
    await screen.findByText("Synthetic arbitrary index units—not measured");

    fireEvent.change(screen.getByLabelText("Latitude (WGS84)"), {
      target: { value: "12.97" },
    });
    fireEvent.change(screen.getByLabelText("Longitude (WGS84)"), {
      target: { value: "77.59" },
    });
    fireEvent.change(screen.getByLabelText("Forecast origin (YYYY-MM)"), {
      target: { value: "2023-05" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(
      await screen.findByText("Synthetic arbitrary index units—not measured")
    ).toBeInTheDocument();
    expect(screen.getByText("Synthetic Groundwater Index")).toBeInTheDocument();
  });

  it("detects synthetic mode from the existing API units field", async () => {
    vi.stubEnv("VITE_DATA_MODE", "production");
    api.fetchHealth.mockResolvedValue({
      httpStatus: 200,
      data: { ...healthResponse, units: "synthetic arbitrary index units" },
    });
    render(<App />);

    expect(await screen.findByRole("note", { name: "Synthetic data notice" })).toBeInTheDocument();
    expect(
      screen.getByText(/arbitrary synthetic index units, not measurements/i)
    ).toBeInTheDocument();
  });

  it("tries audible autoplay, falls back muted, and supports skip and replay", async () => {
    window.sessionStorage.removeItem(INTRO_SESSION_KEY);
    let playAttempts = 0;
    const mutedAtPlay: boolean[] = [];
    const play = vi
      .spyOn(HTMLMediaElement.prototype, "play")
      .mockImplementation(function (this: HTMLMediaElement) {
        playAttempts += 1;
        mutedAtPlay.push(this.muted);
        return playAttempts === 1
          ? Promise.reject(new Error("Autoplay with sound was blocked"))
          : Promise.resolve();
      });
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});

    const firstRender = render(<App />);
    const video = (await screen.findByLabelText(
      "HydroLens introduction video"
    )) as HTMLVideoElement;
    await waitFor(() => expect(play).toHaveBeenCalledTimes(2));

    expect(mutedAtPlay.slice(0, 2)).toEqual([false, true]);
    expect(video.muted).toBe(true);
    expect(await screen.findByRole("button", { name: "Tap to enable sound" }))
      .toBeInTheDocument();
    expect(window.sessionStorage.getItem(INTRO_SESSION_KEY)).toBe("true");

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Tap to enable sound" }));
      await Promise.resolve();
    });
    await waitFor(() => expect(video.muted).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "Mute intro video" }));
    expect(video.muted).toBe(true);
    await screen.findByText("23.50");

    fireEvent.click(screen.getByRole("button", { name: "Skip Intro" }));
    await act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 420));
    });
    expect(screen.queryByRole("dialog", { name: "HydroLens" })).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Introduction Video" })
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Introduction Video" }));
    expect(
      await screen.findByRole("dialog", { name: "HydroLens" })
    ).toBeInTheDocument();
    await waitFor(() => expect(play).toHaveBeenCalledTimes(4));

    firstRender.unmount();
    const secondRender = render(<App />);
    expect(
      screen.queryByRole("dialog", { name: "HydroLens" })
    ).not.toBeInTheDocument();
    await screen.findByText("23.50");
    secondRender.unmount();
  });

  it("does not autoplay the introduction when reduced motion is preferred", () => {
    window.sessionStorage.removeItem(INTRO_SESSION_KEY);
    const originalMatchMedia = Object.getOwnPropertyDescriptor(
      window,
      "matchMedia"
    );
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      value: vi.fn().mockReturnValue({
        matches: true,
        media: "(prefers-reduced-motion: reduce)",
      }),
    });

    expect(shouldShowIntroOnLoad()).toBe(false);

    if (originalMatchMedia) {
      Object.defineProperty(window, "matchMedia", originalMatchMedia);
    } else {
      Reflect.deleteProperty(window, "matchMedia");
    }
  });
});
