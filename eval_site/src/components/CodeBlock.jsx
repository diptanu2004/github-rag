// Gold code with line numbers; key-fact lines are tinted by the judge's label.
const TINT = {
  stated: 'bg-emerald-500/10 border-l-2 border-emerald-500',
  partial: 'bg-amber-500/10 border-l-2 border-amber-500',
  missing: 'bg-rose-500/10 border-l-2 border-rose-500',
  contradicted: 'bg-rose-500/20 border-l-2 border-rose-600',
  null: 'bg-sky-500/10 border-l-2 border-sky-500',
}

export default function CodeBlock({ span, facts = [] }) {
  const marks = {}
  facts.forEach((f, i) => {
    if (f.path !== span.path) return
    for (let n = f.start_line; n <= f.end_line; n++) marks[n] = marks[n] || { label: String(f.label), fact: i + 1 }
  })
  return (
    <div className="overflow-hidden rounded-lg border border-slate-200 dark:border-slate-800">
      <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-800 dark:bg-slate-900">
        <span className="truncate font-mono">{span.path}</span>
        <span className="muted shrink-0">lines {span.start_line}–{span.end_line}</span>
      </div>
      <pre className="max-h-96 overflow-auto bg-white py-1 text-[12px] leading-5 dark:bg-slate-950">
        <code className="block min-w-max font-mono">
          {span.code.map((text, i) => {
            const n = span.start_line + i
            const m = marks[n]
            return (
              <div key={n} className={`flex pr-3 ${m ? TINT[m.label] || TINT.null : 'border-l-2 border-transparent'}`}
                title={m ? `key fact ${m.fact} (${m.label})` : undefined}>
                <span className="w-12 shrink-0 select-none pr-3 text-right text-slate-400 dark:text-slate-600">{n}</span>
                <span className="whitespace-pre">{text || ' '}</span>
              </div>
            )
          })}
          {span.truncated && <div className="muted px-3 py-1 text-xs">… (span continues to line {span.end_line})</div>}
        </code>
      </pre>
    </div>
  )
}
