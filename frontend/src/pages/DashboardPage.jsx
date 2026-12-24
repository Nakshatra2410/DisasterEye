import { Link, useNavigate } from 'react-router-dom';
import { useAnalysis } from '../context/AnalysisContext';
import { DamageBadge, ModelStatusBadge } from '../components/StatusBadges';
import EmptyState from '../components/EmptyState';
import { formatUtcDate } from '../utils/damageColors';

export default function DashboardPage() {
  const navigate = useNavigate();
  const { health, analyses, analysesLoading, currentResult, loadAnalysis, refreshAnalyses } = useAnalysis();

  const completed = analyses.filter((a) => a.status === 'completed');
  const totalBuildings = completed.reduce((acc, a) => acc + (a.total_buildings || 0), 0);
  const totalDamaged = completed.reduce((acc, a) => acc + (a.affected_buildings || 0), 0);
  const avgAffected =
    totalBuildings > 0 ? ((totalDamaged / totalBuildings) * 100).toFixed(1) : '0.0';

  const latestStats = currentResult?.statistics;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Operations Dashboard</h1>
          <p className="text-sm text-slate-400">
            Real-time overview of stored disaster assessments, building counts, and model readiness.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={refreshAnalyses}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-500"
          >
            Refresh
          </button>
          <Link
            to="/analyze"
            className="rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400"
          >
            + New Analysis
          </Link>
        </div>
      </div>

      {/* KPI Cards (strictly real stored counts) */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="text-xs font-medium text-slate-400">Stored Analyses</div>
          <div className="mt-2 font-mono text-2xl font-bold text-white">{analyses.length}</div>
          <div className="mt-1 text-xs text-slate-500">{completed.length} completed</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="text-xs font-medium text-slate-400">Total Buildings Detected</div>
          <div className="mt-2 font-mono text-2xl font-bold text-sky-300">{totalBuildings}</div>
          <div className="mt-1 text-xs text-slate-500">Across completed runs</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="text-xs font-medium text-slate-400">Total Damaged Buildings</div>
          <div className="mt-2 font-mono text-2xl font-bold text-orange-400">{totalDamaged}</div>
          <div className="mt-1 text-xs text-slate-500">{avgAffected}% affected overall</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
          <div className="text-xs font-medium text-slate-400">Model Readiness</div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300">U-Net</span>
            <ModelStatusBadge
              status={health?.models?.unet?.status}
              epoch={health?.models?.unet?.epoch_trained}
            />
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300">Siamese</span>
            <ModelStatusBadge
              status={health?.models?.siamese?.status}
              epoch={health?.models?.siamese?.epoch_trained}
            />
          </div>
        </div>
      </div>

      {/* Active Assessment Severity Breakdown */}
      {latestStats && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Active Assessment Severity Distribution ({currentResult.analysis_id})
              </h2>
              <p className="text-xs text-slate-400">
                Manual review flagged: {latestStats.manual_review_count} / {latestStats.total_buildings} buildings
              </p>
            </div>
            <Link to="/results" className="text-xs font-medium text-sky-400 hover:underline">
              Inspect Full Results &rarr;
            </Link>
          </div>

          <div className="grid gap-3 sm:grid-cols-4">
            {[
              { key: 'no-damage', count: latestStats.counts['no-damage'] },
              { key: 'minor-damage', count: latestStats.counts['minor-damage'] },
              { key: 'major-damage', count: latestStats.counts['major-damage'] },
              { key: 'destroyed', count: latestStats.counts['destroyed'] },
            ].map((item) => (
              <div
                key={item.key}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 flex items-center justify-between"
              >
                <DamageBadge label={item.key} />
                <span className="font-mono text-lg font-bold text-white">{item.count || 0}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Recent Assessments Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-white">Recent Assessments</h2>
          {analysesLoading && <span className="text-xs text-slate-400">Loading...</span>}
        </div>

        {analyses.length === 0 ? (
          <div className="p-6">
            <EmptyState
              title="No Assessments Stored Yet"
              message="Run your first pre/post satellite image pair in New Analysis to populate real dashboard metrics."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 uppercase tracking-wider">
                <tr>
                  <th className="px-4 py-3">Analysis ID</th>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Buildings</th>
                  <th className="px-4 py-3">Affected</th>
                  <th className="px-4 py-3">Created</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {analyses.map((row) => (
                  <tr
                    key={row.analysis_id}
                    className={`hover:bg-slate-800/40 transition ${
                      row.analysis_id === currentResult?.analysis_id ? 'bg-sky-500/5' : ''
                    }`}
                  >
                    <td className="px-4 py-3 font-mono text-sky-300">{row.analysis_id}</td>
                    <td className="px-4 py-3">
                      <span className="font-mono text-slate-200">{row.model_type || '—'}</span>
                      {row.is_smoke_test && (
                        <span className="ml-2 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                          smoke
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[11px] ${
                          row.status === 'completed'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : row.status === 'failed'
                              ? 'bg-rose-500/15 text-rose-300'
                              : 'bg-slate-700 text-slate-300'
                        }`}
                      >
                        {row.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-200">{row.total_buildings}</td>
                    <td className="px-4 py-3 font-mono text-orange-300">
                      {row.affected_buildings} ({row.affected_percentage}%)
                    </td>
                    <td className="px-4 py-3 text-slate-400">{formatUtcDate(row.created_at)}</td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={async () => {
                          await loadAnalysis(row.analysis_id);
                          navigate('/results');
                        }}
                        className="rounded-md border border-slate-700 px-2.5 py-1 text-slate-200 hover:border-sky-500 hover:text-sky-300"
                      >
                        Inspect
                      </button>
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
