import { useAnalysis } from '../context/AnalysisContext';
import EmptyState from '../components/EmptyState';
import { DamageBadge } from '../components/StatusBadges';
import { getPdfReportUrl, resolveArtifactUrl } from '../services/api';
import { formatUtcDate } from '../utils/damageColors';

export default function ReportsPage() {
  const { currentResult } = useAnalysis();

  if (!currentResult || currentResult.status !== 'completed') {
    return (
      <EmptyState
        title="No Completed Assessment for Report Export"
        message="Complete an analysis first to preview and download its PDF assessment report."
      />
    );
  }

  const { statistics: stats, buildings, artifacts } = currentResult;
  const flagged = buildings.filter((b) => b.needs_manual_review);
  const pdfUrl = getPdfReportUrl(currentResult.analysis_id);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Disaster Assessment Reports</h1>
          <p className="text-sm text-slate-400">
            Preview structured findings and download the generated ReportLab PDF report.
          </p>
        </div>
        <a
          href={pdfUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400"
        >
          Download PDF Report
        </a>
      </div>

      {/* Report Preview Sheet */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-6">
        <div className="flex flex-wrap justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <div className="text-xs font-mono uppercase text-sky-400">DisasterEye Assessment Summary</div>
            <h2 className="text-lg font-bold text-white mt-1">Analysis ID: {currentResult.analysis_id}</h2>
          </div>
          <div className="text-xs text-slate-400 space-y-1 text-right font-mono">
            <div>Model: {currentResult.model_type} ({currentResult.model_status})</div>
            <div>Completed: {formatUtcDate(currentResult.completed_at)}</div>
            <div>Dimensions: {currentResult.width}&times;{currentResult.height} px</div>
          </div>
        </div>

        {/* Visual Thumbnails */}
        <div className="grid gap-4 sm:grid-cols-4">
          {[
            { label: 'Pre-Disaster', url: artifacts.pre_image_url },
            { label: 'Post-Disaster', url: artifacts.post_image_url },
            { label: 'Predicted Mask', url: artifacts.mask_url },
            { label: 'Damage Overlay', url: artifacts.overlay_blended_url },
          ].map((panel) => (
            <div key={panel.label} className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-center space-y-2">
              <img
                src={resolveArtifactUrl(panel.url)}
                alt={panel.label}
                className="h-36 w-full object-contain rounded"
              />
              <div className="text-xs font-medium text-slate-300">{panel.label}</div>
            </div>
          ))}
        </div>

        {/* Counts Summary */}
        <div className="grid gap-3 sm:grid-cols-4">
          {['no-damage', 'minor-damage', 'major-damage', 'destroyed'].map((key) => (
            <div
              key={key}
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 flex items-center justify-between"
            >
              <DamageBadge label={key} />
              <div className="text-right font-mono">
                <div className="text-base font-bold text-white">{stats?.counts?.[key] || 0}</div>
                <div className="text-[11px] text-slate-400">{stats?.percentages?.[key] || 0}%</div>
              </div>
            </div>
          ))}
        </div>

        {/* Manual Review Section */}
        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-white">
            Manual Inspection Recommendations ({flagged.length} buildings flagged)
          </h3>
          {flagged.length === 0 ? (
            <p className="text-xs text-slate-400">No buildings exceeded uncertainty thresholds.</p>
          ) : (
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 divide-y divide-slate-800 text-xs">
              {flagged.slice(0, 8).map((b) => (
                <div key={b.building_id} className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-sky-300">Building #{b.building_id}</span>
                  <DamageBadge label={b.damage_label} />
                  <span className="text-slate-400">{b.review_reason}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Limitations */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-xs text-slate-400 space-y-1">
          <div className="font-semibold text-slate-200">Important Limitations Included in PDF</div>
          <p>
            1. Assesses visible structural building damage only; does not identify trapped people, survivors, or casualties.
          </p>
          <p>
            2. Confidence, predictive entropy, and Grad-CAM maps are uncalibrated interpretability cues requiring human review for borderline predictions.
          </p>
        </div>
      </div>
    </div>
  );
}
