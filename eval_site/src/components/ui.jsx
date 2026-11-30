export function Section({ title, subtitle, children, right, className = 'mt-8 first:mt-0' }) {
  return (
    <section className={className}>
      <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">{title}</h2>
          {subtitle && <p className="muted mt-0.5 max-w-3xl text-sm">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  )
}

export function Stat({ label, value, sub, tone = 'default' }) {
  const tones = {
    default: 'text-slate-900 dark:text-white',
    good: 'text-emerald-600 dark:text-emerald-400',
    bad: 'text-rose-600 dark:text-rose-400',
    warn: 'text-amber-600 dark:text-amber-400',
  }
  return (
    <div className="card p-4">
      <div className="muted text-xs font-medium uppercase tracking-wide">{label}</div>
      <div className={`tabular mt-1 text-3xl font-semibold ${tones[tone]}`}>{value}</div>
      {sub && <div className="muted mt-1 text-xs">{sub}</div>}
    </div>
  )
}

const BADGE = {
  slate: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300',
  green: 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200 dark:bg-emerald-950 dark:text-emerald-300 dark:ring-emerald-900',
  red: 'bg-rose-50 text-rose-700 ring-1 ring-rose-200 dark:bg-rose-950 dark:text-rose-300 dark:ring-rose-900',
  amber: 'bg-amber-50 text-amber-800 ring-1 ring-amber-200 dark:bg-amber-950 dark:text-amber-300 dark:ring-amber-900',
  blue: 'bg-sky-50 text-sky-700 ring-1 ring-sky-200 dark:bg-sky-950 dark:text-sky-300 dark:ring-sky-900',
  violet: 'bg-violet-50 text-violet-700 ring-1 ring-violet-200 dark:bg-violet-950 dark:text-violet-300 dark:ring-violet-900',
}

export function Badge({ color = 'slate', children, title }) {
  return (
    <span title={title} className={`inline-flex items-center rounded-md px-1.5 py-0.5 text-xs font-medium ${BADGE[color]}`}>
      {children}
    </span>
  )
}

// A horizontal bar for a 0–1 value, with an optional CI whisker.
export function Bar({ value, ci, color = 'bg-sky-500' }) {
  const w = Math.max(0, Math.min(1, value ?? 0)) * 100
  return (
    <div className="relative h-2.5 w-full rounded-full bg-slate-100 dark:bg-slate-800">
      <div className={`h-2.5 rounded-full ${color}`} style={{ width: `${w}%` }} />
      {ci && (
        <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-slate-900/40 dark:bg-white/50"
          style={{ left: `${ci[0] * 100}%`, width: `${(ci[1] - ci[0]) * 100}%` }} />
      )}
    </div>
  )
}

export function Table({ head, rows, className = '' }) {
  return (
    <div className={`card overflow-x-auto ${className}`}>
      <table className="w-full text-left text-sm">
        <thead className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:text-slate-400">
          <tr>{head.map((h, i) => <th key={i} className={`px-3 py-2 font-medium ${i ? 'text-right' : ''}`}>{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {rows.map((r, i) => (
            <tr key={i}>{r.map((c, j) => <td key={j} className={`tabular px-3 py-2 ${j ? 'text-right' : ''}`}>{c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export const outcomeBadge = (q) => {
  const ok = q.full?.answer_ok
  if (ok == null) return <Badge>not judged</Badge>
  return ok ? <Badge color="green">answer ok</Badge> : <Badge color="red">answer wrong</Badge>
}

export const retrievalBadge = (q) => {
  const r = q.retrieval
  if (!r) return null
  if (r.ctx_full) return <Badge color="blue" title="Every gold span reached the LLM's context">all gold in context</Badge>
  if (r.ctx_hit) return <Badge color="amber" title="Some, not all, gold spans reached the context">part of gold in context</Badge>
  return <Badge color="red" title="No gold span reached the context">gold not in context</Badge>
}
