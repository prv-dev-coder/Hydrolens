import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

interface ForecastMapProps {
  latitude: number | null;
  longitude: number | null;
  radiusKm?: number | null;
}

const INITIAL_CENTER: L.LatLngExpression = [12.9686630622, 77.5894037082];
const TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";

export function ForecastMap({
  latitude,
  longitude,
  radiusKm = null,
}: ForecastMapProps) {
  const mapElement = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const coordinateMarker = useRef<L.CircleMarker | null>(null);
  const searchRadius = useRef<L.Circle | null>(null);
  const tileErrorCount = useRef(0);
  const [tileStatus, setTileStatus] = useState<"loading" | "ready" | "unavailable">(
    "loading"
  );

  const hasCoordinate =
    latitude !== null &&
    longitude !== null &&
    Number.isFinite(latitude) &&
    Number.isFinite(longitude) &&
    latitude >= -90 &&
    latitude <= 90 &&
    longitude >= -180 &&
    longitude <= 180;

  useEffect(() => {
    if (!mapElement.current) return;

    const leafletMap = L.map(mapElement.current, {
      center: INITIAL_CENTER,
      zoom: 12,
      zoomControl: false,
      scrollWheelZoom: true,
      zoomAnimation: true,
    });
    map.current = leafletMap;

    const tiles = L.tileLayer(TILE_URL, {
      maxZoom: 19,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a>',
    });
    tiles.on("tileload", () => {
      setTileStatus((current) => (current === "unavailable" ? current : "ready"));
    });
    tiles.on("tileerror", () => {
      tileErrorCount.current += 1;
      if (tileErrorCount.current >= 3) setTileStatus("unavailable");
    });
    tiles.addTo(leafletMap);
    L.control.zoom({ position: "bottomright" }).addTo(leafletMap);

    const resizeObserver =
      typeof ResizeObserver === "undefined"
        ? null
        : new ResizeObserver(() => leafletMap.invalidateSize());
    resizeObserver?.observe(mapElement.current);

    return () => {
      resizeObserver?.disconnect();
      leafletMap.remove();
      map.current = null;
      coordinateMarker.current = null;
      searchRadius.current = null;
    };
  }, []);

  useEffect(() => {
    const leafletMap = map.current;
    if (!leafletMap || !hasCoordinate) {
      coordinateMarker.current?.remove();
      searchRadius.current?.remove();
      coordinateMarker.current = null;
      searchRadius.current = null;
      return;
    }

    const location: L.LatLngExpression = [latitude, longitude];
    const zoom = leafletMap.getZoom();
    const mapWidth = leafletMap.getSize().x;
    const markerX = Math.min(mapWidth * 0.85, 347);
    const focusOffsetX = Math.max(0, markerX - mapWidth / 2);
    const mapCenter = leafletMap.unproject(
      leafletMap.project(location, zoom).subtract([focusOffsetX, 0]),
      zoom
    );
    if (leafletMap.distance(leafletMap.getCenter(), mapCenter) > 250_000) {
      leafletMap.setView(mapCenter, zoom, { animate: false });
    } else {
      leafletMap.flyTo(mapCenter, zoom, { duration: 0.55 });
    }

    if (coordinateMarker.current) {
      coordinateMarker.current.setLatLng(location);
    } else {
      coordinateMarker.current = L.circleMarker(location, {
        radius: 7,
        color: "#b9fbff",
        weight: 2,
        fillColor: "#20cddd",
        fillOpacity: 1,
      })
        .bindTooltip("Selected search coordinate", {
          direction: "top",
          offset: [0, -8],
          className: "map-coordinate-tooltip",
        })
        .addTo(leafletMap);
    }

    if (radiusKm !== null && Number.isFinite(radiusKm) && radiusKm > 0) {
      if (searchRadius.current) {
        searchRadius.current.setLatLng(location).setRadius(radiusKm * 1000);
      } else {
        searchRadius.current = L.circle(location, {
          radius: radiusKm * 1000,
          color: "#46dce8",
          weight: 1.5,
          opacity: 0.85,
          dashArray: "5 7",
          fillColor: "#28b9d1",
          fillOpacity: 0.08,
          interactive: false,
        }).addTo(leafletMap);
      }
    } else {
      searchRadius.current?.remove();
      searchRadius.current = null;
    }
  }, [hasCoordinate, latitude, longitude, radiusKm]);

  const mapLabel = hasCoordinate
    ? `Map showing Search coordinate at latitude ${latitude.toFixed(4)}, longitude ${longitude.toFixed(4)}`
    : "Map awaiting a valid search coordinate";

  return (
    <div
      ref={mapElement}
      className="leaflet-map"
      role="region"
      aria-label={mapLabel}
      data-testid="geographic-map"
    >
      {tileStatus === "unavailable" && (
        <div className="map-tile-notice" role="status">
          Basemap tiles are unavailable. The coordinate search and forecast remain
          available.
        </div>
      )}
      {!hasCoordinate && (
        <div className="map-empty-notice" role="status">
          Enter a valid coordinate to move the map.
        </div>
      )}
    </div>
  );
}
