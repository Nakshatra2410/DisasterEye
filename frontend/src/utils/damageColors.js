export const DAMAGE_CATEGORIES = [
  {
    key: 'no-damage',
    label: 'No Damage',
    color: '#22c55e',
    bgClass: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    dotClass: 'bg-emerald-500',
    description: 'Intact structure with no visible impact.',
  },
  {
    key: 'minor-damage',
    label: 'Minor Damage',
    color: '#facc15',
    bgClass: 'bg-yellow-400/15 text-yellow-300 border-yellow-400/40',
    dotClass: 'bg-yellow-400',
    description: 'Partial roof/facade damage; structure remains standing.',
  },
  {
    key: 'major-damage',
    label: 'Major Damage',
    color: '#f97316',
    bgClass: 'bg-orange-500/15 text-orange-300 border-orange-500/40',
    dotClass: 'bg-orange-500',
    description: 'Severe structural failure or partial collapse.',
  },
  {
    key: 'destroyed',
    label: 'Destroyed',
    color: '#ef4444',
    bgClass: 'bg-red-500/15 text-red-300 border-red-500/40',
    dotClass: 'bg-red-500',
    description: 'Complete structural collapse, washout, or burnout.',
  },
];

export const DAMAGE_COLOR_MAP = Object.fromEntries(
  DAMAGE_CATEGORIES.map((c) => [c.key, c])
);

export function formatUtcDate(isoString) {
  if (!isoString) return '—';
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return isoString;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}
