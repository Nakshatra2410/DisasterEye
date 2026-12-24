import { useState } from 'react';
import { useAnalysis } from '../context/AnalysisContext';
import EmptyState from '../components/EmptyState';
import DamageLegend from '../components/DamageLegend';
import { resolveArtifactUrl } from '../services/api';

export default function ComparisonPage() {
  const { currentResult } = useAnalysis();
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [viewMode, setViewMode] = useState('side-by-side'); // side-by-side | swipe
  const [swipePos, setSwipePos] = useState(50);
  const [overlayLayer, setOverlayLayer] = useState('overlay_rgba');
  const [overlayOpacity, setOverlayOpacity] = useState(0.75);

  if (!currentResult || currentResult.status !== 'completed') {
    return <EmptyState />;
  }

  const { artifacts } = currentResult;
  const preUrl = resolveArtifactUrl(artifacts.pre_image_url);
  const postUrl = resolveArtifactUrl(artifacts.post_image_url);

  const layerUrls = {
    none: '',
    overlay_rgba: resolveArtifactUrl(artifacts.overlay_rgba_url),
    mask: resolveArtifactUrl(artifacts.mask_url),
    gradcam_post: resolveArtifactUrl(artifacts.gradcam_post_url),
    gradcam_pre: resolveArtifactUrl(artifacts.gradcam_pre_url),
    entropy: resolveArtifactUrl(artifacts.entropy_url),
  };

  const activeOverlayUrl = layerUrls[overlayLayer] || '';

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.2 : -0.2;
    setZoom((z) => Math.min(5, Math.max(1, Number((z + delta).toFixed(2)))));
  };

  const handleMouseDown = (e) => {
    setDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e) => {
    if (!dragging) return;
    setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const transformStyle = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: 'center center',
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Before-and-After Comparison</h1>
          <p className="text-sm text-slate-400">
            Synchronized zoom &amp; pan viewer with toggleable segmentation and Grad-CAM overlays.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setViewMode('side-by-side')}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium border ${
              viewMode === 'side-by-side'
                ? 'border-sky-500 bg-sky-500/15 text-sky-300'
                : 'border-slate-700 bg-slate-900 text-slate-300'
            }`}
          >
            Side-by-Side Sync
          </button>
          <button
            type="button"
            onClick={() => setViewMode('swipe')}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium border ${
              viewMode === 'swipe'
                ? 'border-sky-500 bg-sky-500/15 text-sky-300'
                : 'border-slate-700 bg-slate-900 text-slate-300'
            }`}
          >
            Swipe Slider
          </button>
        </div>
      </div>

      {/* Controls Toolbar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <label className="text-xs text-slate-400">Overlay Layer:</label>
          <select
            value={overlayLayer}
            onChange={(e) => setOverlayLayer(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="none">None (Raw Imagery)</option>
            <option value="overlay_rgba">Damage Segmentation Overlay</option>
            <option value="mask">Full Damage Mask</option>
            {artifacts.gradcam_post_url && <option value="gradcam_post">Post-Image Grad-CAM</option>}
            {artifacts.gradcam_pre_url && <option value="gradcam_pre">Pre-Image Grad-CAM</option>}
            {artifacts.entropy_url && <option value="entropy">Predictive Entropy (Uncertainty)</option>}
          </select>

          {activeOverlayUrl && (
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span>Opacity:</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="w-24 accent-sky-500"
              />
              <span className="font-mono text-slate-200">{Math.round(overlayOpacity * 100)}%</span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
          >
            &minus;
          </button>
          <span className="font-mono text-xs text-sky-300 w-12 text-center">{zoom.toFixed(2)}x</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(5, Number((z + 0.25).toFixed(2))))}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
          >
            +
          </button>
          <button
            type="button"
            onClick={resetView}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:text-white"
          >
            Reset
          </button>
        </div>
      </div>

      {/* Viewer Canvas */}
      {viewMode === 'side-by-side' ? (
        <div
          className="grid gap-4 md:grid-cols-2 select-none"
          onMouseUp={() => setDragging(false)}
          onMouseLeave={() => setDragging(false)}
        >
          {[
            { title: 'Pre-Disaster Image', src: preUrl, applyOverlay: overlayLayer === 'gradcam_pre' },
            { title: 'Post-Disaster Image', src: postUrl, applyOverlay: overlayLayer !== 'gradcam_pre' },
          ].map((panel) => (
            <div key={panel.title} className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-200">{panel.title}</span>
                <span className="font-mono text-slate-400">Drag to pan • Scroll to zoom</span>
              </div>
              <div
                onWheel={handleWheel}
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                className="relative h-[420px] overflow-hidden bg-slate-950 cursor-grab active:cursor-grabbing flex items-center justify-center"
              >
                <div className="relative w-full h-full flex items-center justify-center" style={transformStyle}>
                  <img
                    src={panel.src}
                    alt={panel.title}
                    draggable={false}
                    className="max-h-full max-w-full object-contain"
                  />
                  {activeOverlayUrl && panel.applyOverlay && (
                    <img
                      src={activeOverlayUrl}
                      alt="Overlay"
                      draggable={false}
                      style={{ opacity: overlayOpacity }}
                      className="absolute inset-0 m-auto max-h-full max-w-full object-contain pointer-events-none"
                    />
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between text-xs text-slate-300">
            <span>Left: Pre-Disaster</span>
            <input
              type="range"
              min="0"
              max="100"
              value={swipePos}
              onChange={(e) => setSwipePos(Number(e.target.value))}
              className="w-64 accent-sky-500"
            />
            <span>Right: Post-Disaster + Overlay</span>
          </div>
          <div className="relative mx-auto h-[460px] max-w-2xl overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
            <img src={postUrl} alt="Post" className="absolute inset-0 h-full w-full object-contain" />
            {activeOverlayUrl && (
              <img
                src={activeOverlayUrl}
                alt="Overlay"
                style={{ opacity: overlayOpacity }}
                className="absolute inset-0 h-full w-full object-contain pointer-events-none"
              />
            )}
            <div
              className="absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - swipePos}% 0 0)` }}
            >
              <img src={preUrl} alt="Pre" className="h-full w-full object-contain" />
            </div>
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-sky-400 shadow-[0_0_8px_rgba(56,189,248,0.8)]"
              style={{ left: `${swipePos}%` }}
            />
          </div>
        </div>
      )}

      <DamageLegend compact />
    </div>
  );
}
