import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useAnalysis } from '../context/AnalysisContext';
import EmptyState from '../components/EmptyState';
import DamageLegend from '../components/DamageLegend';
import { DamageBadge } from '../components/StatusBadges';
import { resolveArtifactUrl } from '../services/api';

export default function ResultsPage() {
  const { currentResult } = useAnalysis();
  const [onlyReview, setOnlyReview] = useState(false);

  if (!currentResult || currentResult.status !== 'completed') {
    return <EmptyState />;
  }

  const { statistics: stats, buildings, artifacts } = currentResult;
  const displayedBuildings = onlyReview ? buildings.filter((b) => b.needs_manual_review) : buildings;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Damage Detection Results</h1>
          <p className="text-sm text-slate-400">
            Analysis <span className="font-mono text-sky-300">{currentResult.analysis_id}</span> • Model:{' '}
            <span className="font-mono text-slate-200">{currentResult.model_type}</span> • Latency:{' '}
            <span className="font-mono text-slate-200">{currentResult.inference_time_ms} ms</span>
          </p>
        </div>
        <div className="flex gap-2">
          <Link
            to="/map"
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-sky-500"
          >
            View on Map
          </Link>
          <Link
            to="/reports"
            className="rounded-lg bg-sky-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400"
          >
            Export PDF Report
          </Link>
        </div>
      </div>

      {/* Summary KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Buildings Detected</div>
          <div className="mt-1 font-mono text-2xl font-bold text-white">{stats?.total_buildings || 0}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Affected Buildings</div>
          <div className="mt-1 font-mono text-2xl font-bold text-orange-400">
            {stats?.affected_buildings || 0}{' '}
            <span className="text-sm font-normal text-slate-400">({stats?.affected_percentage || 0}%)</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Flagged for Manual Review</div>
          <div className="mt-1 font-mono text-2xl font-bold text-sky-300">{stats?.manual_review_count || 0}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Mean Predictive Entropy</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-200">{stats?.mean_image_entropy ?? '—'}</div>
        </div>
      </div>

      <DamageLegend />

      {/* Visual Segmentation Outputs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {[
          { title: 'Post-Disaster Input', url: artifacts.post_image_url },
          { title: 'Predicted Damage Mask', url: artifacts.mask_url },
          { title: 'Colored Damage Overlay', url: artifacts.overlay_blended_url },
          { title: 'Predictive Entropy (Uncertainty)', url: artifacts.entropy_url },
          { title: 'Post-Image Grad-CAM', url: artifacts.gradcam_post_url },
          { title: 'Pre-Image Grad-CAM', url: artifacts.gradcam_pre_url },
        ]
          .filter((item) => item.url)
          .map((item) => (
            <div key={item.title} className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-800 text-xs font-semibold text-slate-200">
                {item.title}
              </div>
              <div className="bg-slate-950 p-2 flex items-center justify-center h-64">
                <img
                  src={resolveArtifactUrl(item.url)}
                  alt={item.title}
                  className="max-h-full max-w-full object-contain rounded"
                />
              </div>
            </div>
          ))}
      </div>

      {/* Explainability & Uncertainty Honesty Notice */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-xs text-slate-400 space-y-1">
        <div>
          <strong className="text-slate-200">Uncertainty Note:</strong> {stats?.confidence_note}
        </div>
        {currentResult.explainability_disclaimer && (
          <div>
            <strong className="text-slate-200">Explainability Note ({currentResult.explainability_target_class}):</strong>{' '}
            {currentResult.explainability_disclaimer}
          </div>
        )}
      </div>

      {/* Building-Level Predictions Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold text-white">
            Detected Building Instances ({displayedBuildings.length})
          </h2>
          <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={onlyReview}
              onChange={(e) => setOnlyReview(e.target.checked)}
              className="rounded border-slate-600 bg-slate-900 text-sky-500"
            />
            <span>Show manual-review flagged only</span>
          </label>
        </div>

        {displayedBuildings.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-400">
            No building regions matched the current filter.
          </div>
        ) : (
          <div className="overflow-x-auto max-h-[420px]">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-950 text-slate-400 uppercase tracking-wider">
                <tr>
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Severity</th>
                  <th className="px-4 py-3">Area (px)</th>
                  <th className="px-4 py-3">Softmax Score*</th>
                  <th className="px-4 py-3">Entropy</th>
                  <th className="px-4 py-3">Top-2 Margin</th>
                  <th className="px-4 py-3">Inspection Flag</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {displayedBuildings.map((b) => (
                  <tr key={b.building_id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-2.5 font-mono text-slate-200">#{b.building_id}</td>
                    <td className="px-4 py-2.5">
                      <DamageBadge label={b.damage_label} />
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">{b.area_pixels}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">{b.mean_confidence.toFixed(3)}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">{b.mean_entropy.toFixed(3)}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">{b.prob_margin.toFixed(3)}</td>
                    <td className="px-4 py-2.5">
                      {b.needs_manual_review ? (
                        <span className="inline-flex items-center rounded bg-sky-500/15 border border-sky-500/30 px-2 py-0.5 text-[11px] text-sky-300">
                          Review: {b.review_reason}
                        </span>
                      ) : (
                        <span className="text-slate-500">Clear</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
