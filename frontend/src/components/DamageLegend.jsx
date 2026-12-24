import { DAMAGE_CATEGORIES } from '../utils/damageColors';

export default function DamageLegend({ compact = false }) {
  return (
    <div className={`flex flex-wrap items-center gap-3 ${compact ? 'text-xs' : 'text-sm'}`}>
      {DAMAGE_CATEGORIES.map((cat) => (
        <div
          key={cat.key}
          className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5"
          title={cat.description}
        >
          <span className={`h-2.5 w-2.5 rounded-sm ${cat.dotClass}`} />
          <span className="font-medium text-slate-200">{cat.label}</span>
        </div>
      ))}
      <div className="flex items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5">
        <span className="h-2.5 w-2.5 rounded-sm border-2 border-sky-400" />
        <span className="font-medium text-sky-300">Manual Review Flagged</span>
      </div>
    </div>
  );
}
