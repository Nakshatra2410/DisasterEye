import { useEffect, useRef } from 'react';
import L from 'leaflet';
import { useAnalysis } from '../context/AnalysisContext';
import EmptyState from '../components/EmptyState';
import DamageLegend from '../components/DamageLegend';
import { DAMAGE_COLOR_MAP } from '../utils/damageColors';
import { resolveArtifactUrl } from '../services/api';

export default function MapPage() {
  const { currentResult } = useAnalysis();
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);

  useEffect(() => {
    if (!currentResult || currentResult.status !== 'completed' || !mapContainerRef.current) {
      return undefined;
    }

    // Clean previous Leaflet instance on analysis change
    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }

    const isGeo = Boolean(currentResult.georeferenced && currentResult.geojson?.features?.length);

    if (isGeo) {
      const map = L.map(mapContainerRef.current, { zoomControl: true }).setView([0, 0], 2);
      const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors',
        maxZoom: 19,
      });
      const satLayer = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        {
          attribution: 'Tiles &copy; Esri',
          maxZoom: 19,
        }
      );
      satLayer.addTo(map);
      L.control.layers({ 'Satellite Imagery': satLayer, 'OpenStreetMap': osmLayer }).addTo(map);

      const layer = L.geoJSON(currentResult.geojson, {
        style: (feature) => {
          const label = feature?.properties?.damage_label;
          const color = DAMAGE_COLOR_MAP[label]?.color || '#38bdf8';
          return {
            color: feature?.properties?.needs_manual_review ? '#38bdf8' : color,
            fillColor: color,
            weight: feature?.properties?.needs_manual_review ? 2.5 : 1.5,
            fillOpacity: 0.45,
          };
        },
        onEachFeature: (feature, lyr) => {
          const p = feature.properties;
          lyr.bindPopup(
            `<div style="font-size:12px;line-height:1.5">
              <strong>Building #${p.building_id}</strong><br/>
              Severity: <b>${p.damage_label}</b><br/>
              Softmax Score: ${p.mean_confidence}<br/>
              Coords: ${p.centroid_lat}, ${p.centroid_lon}<br/>
              Manual Review: ${p.needs_manual_review ? 'Yes' : 'No'}
            </div>`
          );
        },
      }).addTo(map);

      const bounds = layer.getBounds();
      if (bounds.isValid()) {
        map.fitBounds(bounds, { padding: [30, 30] });
      }
      mapInstanceRef.current = map;
    } else {
      // Non-georeferenced fallback: Leaflet CRS.Simple image-coordinate spatial map (no fake lat/lon)
      const w = currentResult.width || 512;
      const h = currentResult.height || 512;
      const bounds = [
        [0, 0],
        [h, w],
      ];
      const map = L.map(mapContainerRef.current, {
        crs: L.CRS.Simple,
        minZoom: -2,
        maxZoom: 4,
      });

      const postUrl = resolveArtifactUrl(currentResult.artifacts.post_image_url);
      L.imageOverlay(postUrl, bounds).addTo(map);

      (currentResult.buildings || []).forEach((b) => {
        const [x0, y0, x1, y1] = b.bbox;
        // Convert top-down pixel Y to Leaflet CRS.Simple bottom-up Y
        const rectBounds = [
          [h - y1, x0],
          [h - y0, x1],
        ];
        const color = DAMAGE_COLOR_MAP[b.damage_label]?.color || '#38bdf8';
        const rect = L.rectangle(rectBounds, {
          color: b.needs_manual_review ? '#38bdf8' : color,
          fillColor: color,
          weight: b.needs_manual_review ? 2 : 1.5,
          fillOpacity: 0.35,
        }).addTo(map);

        rect.bindPopup(
          `<div style="font-size:12px;line-height:1.5">
            <strong>Building #${b.building_id}</strong><br/>
            Severity: <b>${b.damage_label}</b><br/>
            Pixel Centroid: (${b.centroid[0]}, ${b.centroid[1]})<br/>
            Softmax Score: ${b.mean_confidence}<br/>
            Manual Review: ${b.needs_manual_review ? 'Yes' : 'No'}
          </div>`
        );
      });

      map.fitBounds(bounds);
      mapInstanceRef.current = map;
    }

    return () => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
    };
  }, [currentResult]);

  if (!currentResult || currentResult.status !== 'completed') {
    return <EmptyState />;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Geographical Visualization</h1>
          <p className="text-sm text-slate-400">
            Interactive Leaflet spatial viewer for analysis{' '}
            <span className="font-mono text-sky-300">{currentResult.analysis_id}</span>.
          </p>
        </div>
        <span
          className={`rounded-full border px-3 py-1 font-mono text-xs ${
            currentResult.georeferenced
              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
              : 'border-amber-500/40 bg-amber-500/15 text-amber-200'
          }`}
        >
          {currentResult.georeferenced
            ? 'Verified Georeferencing (EPSG:4326)'
            : 'Image-Space View (No Coordinates)'}
        </span>
      </div>

      {!currentResult.georeferenced && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <strong>Geospatial Integrity Notice:</strong> This image pair has no embedded GeoTIFF CRS or xBD
          geotransform entry, so DisasterEye does <strong>not</strong> invent latitude/longitude coordinates. Displaying
          interactive image-coordinate building polygons instead.
        </div>
      )}

      <div
        ref={mapContainerRef}
        className="h-[520px] w-full rounded-xl border border-slate-800 overflow-hidden"
      />

      <DamageLegend compact />
    </div>
  );
}
