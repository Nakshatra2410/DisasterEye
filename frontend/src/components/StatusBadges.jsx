import { DAMAGE_COLOR_MAP } from '../utils/damageColors';

export function DamageBadge({ label }) {
  const info = DAMAGE_COLOR_MAP[label] || {
    label: label || 'Unknown',
    bgClass: 'bg-slate-700/40 text-slate-300 border-slate-600',
    dotClass: 'bg-slate-400',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${info.bgClass}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${info.dotClass}`} />
      {info.label}
    </span>
  );
}

export function ModelStatusBadge({ status, epoch }) {
  const styles = {
    trained: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    smoke_test: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
    unavailable: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
  };
  const labels = {
    trained: `Trained${epoch ? ` (${epoch} ep)` : ''}`,
    smoke_test: `Smoke Test${epoch ? ` (${epoch} ep)` : ''}`,
    unavailable: 'Unavailable',
  };
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-xs ${styles[status] || styles.unavailable}`}>
      {labels[status] || status || 'Unknown'}
    </span>
  );
}
