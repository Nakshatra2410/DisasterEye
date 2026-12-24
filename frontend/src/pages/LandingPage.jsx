import { Link } from 'react-router-dom';
import { useAnalysis } from '../context/AnalysisContext';
import { ModelStatusBadge } from '../components/StatusBadges';

const CAPABILITIES = [
  {
    title: 'Multi-Temporal Siamese Comparison',
    desc: 'Shared-weight PyTorch Siamese U-Net compares aligned pre-disaster and post-disaster satellite imagery across five spatial scales.',
  },
  {
    title: '4-Tier Structural Damage Masks',
    desc: 'Pixel-wise segmentation across No Damage (Green), Minor (Yellow), Major (Orange), and Destroyed (Red), plus building-instance aggregation.',
  },
  {
    title: 'Uncertainty & Grad-CAM Explainability',
    desc: 'Computes predictive entropy and softmax probability margins to flag ambiguous buildings for human manual inspection alongside Grad-CAM overlays.',
  },
  {
    title: 'Geospatial Mapping & PDF Reports',
    desc: 'Projects real WGS 84 footprints onto Leaflet when geotransforms exist (never inventing coordinates) and generates downloadable ReportLab PDFs.',
  },
];

const WORKFLOW_STEPS = [
  { step: '01', title: 'Upload Imagery Pair', desc: 'Select aligned pre-disaster and post-disaster satellite/aerial images.' },
  { step: '02', title: 'Deep Change Detection', desc: 'Run Siamese U-Net or Baseline U-Net inference on FastAPI.' },
  { step: '03', title: 'Inspect & Verify', desc: 'Review overlays, synchronized zoom comparison, Grad-CAM, and flagged buildings.' },
  { step: '04', title: 'Export Assessment', desc: 'Persist results in PostgreSQL/PostGIS and download a formal PDF report.' },
];

export default function LandingPage() {
  const { health } = useAnalysis();

  return (
    <div className="space-y-10">
      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-navy-900 via-slate-900 to-slate-950 p-8 sm:p-10">
        <div className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-mono text-sky-300">
            xBD Benchmark • PyTorch • FastAPI • PostGIS • React
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-white">
            DisasterEye — Explainable Aerial Building Damage Assessment &amp; Change Detection
          </h1>
          <p className="text-base text-slate-300 leading-relaxed">
            Compare pre-disaster and post-disaster satellite imagery to segment building footprints,
            classify structural damage severity, highlight uncertain predictions for manual review,
            and generate actionable disaster intelligence reports.
          </p>

          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
            <strong>Scope Boundary:</strong> DisasterEye assesses <em>visible structural building damage</em> from
            overhead imagery only. It does not detect trapped people, survivors, casualties, or human life status.
          </div>

          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              to="/analyze"
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-sky-400"
            >
              Start New Analysis
            </Link>
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-5 py-3 text-sm font-semibold text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              Open Operations Dashboard
            </Link>
          </div>
        </div>
      </section>

      {/* Capabilities Grid */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-100">Core System Capabilities</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          {CAPABILITIES.map((cap) => (
            <div key={cap.title} className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
              <h3 className="text-sm font-semibold text-sky-300">{cap.title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed">{cap.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How It Works */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-100">How It Works</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {WORKFLOW_STEPS.map((s) => (
            <div key={s.step} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-2">
              <div className="font-mono text-xs font-bold text-sky-400">STEP {s.step}</div>
              <div className="text-sm font-semibold text-slate-100">{s.title}</div>
              <p className="text-xs text-slate-400 leading-relaxed">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Live Technology & Model Status */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-100">Technology &amp; Live Engine Readiness</h2>
          <span className="font-mono text-xs text-slate-400">
            Device: {health?.device || 'connecting...'}
          </span>
        </div>
        <div className="grid gap-4 sm:grid-cols-3 text-sm">
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2">
            <div className="text-xs text-slate-400">Baseline Model</div>
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-200">U-Net</span>
              <ModelStatusBadge
                status={health?.models?.unet?.status}
                epoch={health?.models?.unet?.epoch_trained}
              />
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2">
            <div className="text-xs text-slate-400">Change-Detection Model</div>
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-200">Siamese U-Net</span>
              <ModelStatusBadge
                status={health?.models?.siamese?.status}
                epoch={health?.models?.siamese?.epoch_trained}
              />
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2">
            <div className="text-xs text-slate-400">Stack</div>
            <div className="font-mono text-xs text-slate-300">
              React + Vite + Tailwind • FastAPI • PyTorch • PostgreSQL + PostGIS • ReportLab
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
