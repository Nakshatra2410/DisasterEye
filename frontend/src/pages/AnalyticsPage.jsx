import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useAnalysis } from '../context/AnalysisContext';
import EmptyState from '../components/EmptyState';
import { DAMAGE_CATEGORIES } from '../utils/damageColors';

export default function AnalyticsPage() {
  const { currentResult, analyses, health } = useAnalysis();

  if (!currentResult || currentResult.status !== 'completed') {
    return (
      <EmptyState
        title="No Completed Analysis for Charts"
        message="Run or select a completed assessment to visualize damage distributions, building metrics, and historical trends."
      />
    );
  }

  const stats = currentResult.statistics;
  const severityData = DAMAGE_CATEGORIES.map((cat) => ({
    name: cat.label,
    count: stats?.counts?.[cat.key] || 0,
    percentage: stats?.percentages?.[cat.key] || 0,
    color: cat.color,
  }));

  const historyData = analyses
    .filter((a) => a.status === 'completed')
    .slice(0, 12)
    .reverse()
    .map((a) => ({
      id: a.analysis_id.slice(0, 6),
      total: a.total_buildings,
      affected: a.affected_buildings,
      affectedPct: a.affected_percentage,
    }));

  const modelStatusData = [
    {
      name: 'Baseline U-Net',
      epoch: health?.models?.unet?.epoch_trained || 0,
      status: health?.models?.unet?.status || 'unavailable',
    },
    {
      name: 'Siamese U-Net',
      epoch: health?.models?.siamese?.epoch_trained || 0,
      status: health?.models?.siamese?.status || 'unavailable',
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Damage &amp; Model Analytics</h1>
        <p className="text-sm text-slate-400">
          Interactive Recharts breakdown for assessment{' '}
          <span className="font-mono text-sky-300">{currentResult.analysis_id}</span> and stored run history.
        </p>
      </div>

      {/* Row 1: Counts Bar + Distribution Donut */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Building Count by Damage Severity</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={severityData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                />
                <Bar dataKey="count" name="Buildings" radius={[6, 6, 0, 0]}>
                  {severityData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Severity Share (%)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={severityData}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={95}
                  paddingAngle={3}
                >
                  {severityData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: Analysis History + Model Training Readiness */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Stored Analysis History (Buildings vs. Affected)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={historyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="id" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                />
                <Legend />
                <Line type="monotone" dataKey="total" name="Total Buildings" stroke="#38bdf8" strokeWidth={2} />
                <Line type="monotone" dataKey="affected" name="Damaged Buildings" stroke="#f97316" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Active Model Checkpoints (Epochs Trained)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelStatusData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} domain={[0, 25]} />
                <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={11} width={110} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                />
                <Bar dataKey="epoch" name="Epochs Completed" fill="#38bdf8" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
