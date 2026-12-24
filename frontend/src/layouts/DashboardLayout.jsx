import { useState } from 'react';
import { Link, NavLink, Outlet } from 'react-router-dom';
import { useAnalysis } from '../context/AnalysisContext';
import { ModelStatusBadge } from '../components/StatusBadges';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', exact: true },
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/analyze', label: 'New Analysis' },
  { to: '/comparison', label: 'Before & After' },
  { to: '/results', label: 'Damage Results' },
  { to: '/analytics', label: 'Analytics' },
  { to: '/map', label: 'Geospatial Map' },
  { to: '/reports', label: 'PDF Reports' },
];

export default function DashboardLayout() {
  const { health, healthError, analyses, selectedId, currentResult, loadAnalysis } = useAnalysis();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const unetStatus = health?.models?.unet;
  const siameseStatus = health?.models?.siamese;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-64 lg:shrink-0 border-b lg:border-b-0 lg:border-r border-slate-800 bg-navy-900/90 backdrop-blur">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800">
          <Link to="/" className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 border border-sky-400/40 text-sky-400 font-bold">
              DE
            </div>
            <div>
              <div className="text-sm font-bold tracking-wide text-slate-100">DisasterEye</div>
              <div className="text-[11px] font-mono text-slate-400">Aerial Damage Intel</div>
            </div>
          </Link>
          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="lg:hidden rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300"
          >
            {mobileMenuOpen ? 'Close' : 'Menu'}
          </button>
        </div>

        <div className={`${mobileMenuOpen ? 'block' : 'hidden'} lg:block p-3 space-y-6`}>
          <nav className="space-y-1">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.exact}
                onClick={() => setMobileMenuOpen(false)}
                className={({ isActive }) =>
                  `flex items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? 'bg-sky-500/15 text-sky-300 border border-sky-500/30'
                      : 'text-slate-300 hover:bg-slate-800/70 hover:text-white border border-transparent'
                  }`
                }
              >
                <span>{item.label}</span>
              </NavLink>
            ))}
          </nav>

          {/* Active Analysis Selector */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Active Assessment
            </div>
            {analyses.length > 0 ? (
              <select
                value={selectedId}
                onChange={(e) => loadAnalysis(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                {analyses.map((a) => (
                  <option key={a.analysis_id} value={a.analysis_id}>
                    {a.analysis_id} ({a.model_type || a.status})
                  </option>
                ))}
              </select>
            ) : (
              <p className="text-xs text-slate-500">No stored analyses yet.</p>
            )}
          </div>

          {/* Live System Telemetry */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Engine Status
              </span>
              <span
                className={`h-2 w-2 rounded-full ${
                  health && !healthError ? 'bg-emerald-400' : 'bg-rose-500'
                }`}
              />
            </div>
            {healthError ? (
              <p className="text-xs text-rose-400">Backend offline: {healthError}</p>
            ) : (
              <div className="space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Siamese U-Net</span>
                  <ModelStatusBadge
                    status={siameseStatus?.status}
                    epoch={siameseStatus?.epoch_trained}
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Baseline U-Net</span>
                  <ModelStatusBadge
                    status={unetStatus?.status}
                    epoch={unetStatus?.epoch_trained}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-400 pt-1 border-t border-slate-800">
                  <span>Storage</span>
                  <span className="font-mono text-slate-300">
                    {health?.database?.backend || 'checking...'}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {currentResult?.is_smoke_test && (
          <div className="border-b border-amber-500/30 bg-amber-500/10 px-6 py-2.5 text-xs text-amber-200">
            <span className="font-semibold">Smoke-Test Weights Active:</span>{' '}
            {currentResult.model_warning ||
              'Results shown were produced by unconverged verification weights. Place full GPU checkpoints in model_checkpoints/ for final predictions.'}
          </div>
        )}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
        <footer className="border-t border-slate-900 px-6 py-3 text-xs text-slate-500 flex flex-wrap justify-between gap-2">
          <span>
            DisasterEye — Visible Structural Building Damage Assessment (Does not detect trapped people or casualties)
          </span>
          <span className="font-mono">xBD / PyTorch / FastAPI / PostgreSQL</span>
        </footer>
      </div>
    </div>
  );
}
