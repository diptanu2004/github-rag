import cytoscape from 'cytoscape'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge, Section } from '../components/ui'
import { go } from '../data'
import { pct } from '../format'

// answer-ok rate -> colour (rose -> amber -> emerald); grey when nothing was asked
function outcomeColor(rate) {
  if (rate == null) return '#94a3b8'
  const stops = [[0, [225, 29, 72]], [0.5, [245, 158, 11]], [1, [16, 185, 129]]]
  let i = 0
  while (i < stops.length - 2 && rate > stops[i + 1][0]) i++
  const [a, ca] = stops[i]
  const [b, cb] = stops[i + 1]
  const t = (rate - a) / (b - a)
  return `rgb(${ca.map((c, k) => Math.round(c + (cb[k] - c) * t)).join(',')})`
}

const dark = () => window.matchMedia?.('(prefers-color-scheme: dark)').matches

function shortName(name, repo) {
  return name === repo ? name : name.startsWith(`${repo}.`) ? name.slice(repo.length + 1) : name
}

function buildElements(mode, graph, data) {
  const outcome = (ids) => {
    const v = ids.map((id) => data.byId[id]?.full?.answer_ok).filter((x) => x != null)
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null
  }
  if (mode === 'modules') {
    const mods = graph.modules.filter((m) => m.eligible_defs > 0 || m.questions.length)
    const ids = new Set(mods.map((m) => m.id))
    return [
      ...mods.map((m) => ({ data: {
        id: m.id, label: shortName(m.name, data.meta.repo), kind: 'module',
        size: 18 + Math.sqrt(m.eligible_defs) * 7, color: outcomeColor(m.answer_ok),
        border: m.questions.length ? 2 : 0,
      } })),
      ...graph.imports.filter((e) => ids.has(e.src) && ids.has(e.dst)).map((e, i) => ({ data: {
        id: `i${i}`, source: e.src, target: e.dst, width: 0.6 + Math.log2(1 + e.weight) * 0.5, kind: 'imports',
      } })),
    ]
  }
  // definitions: every sampled definition plus its direct call/inheritance neighbours
  const defs = new Map(graph.modules.flatMap((m) => m.defs.map((d) => [d.id, { ...d, module: m.name }])))
  const sampled = new Set([...defs.values()].filter((d) => d.questions.length).map((d) => d.id))
  const keep = new Set(sampled)
  const edges = graph.def_edges.filter((e) => sampled.has(e.src) || sampled.has(e.dst))
  edges.forEach((e) => { keep.add(e.src); keep.add(e.dst) })
  return [
    ...[...keep].map((id) => {
      const d = defs.get(id)
      const asked = d.questions.length > 0
      return { data: {
        id, label: d.name.split('.').slice(-2).join('.'), kind: d.kind,
        size: asked ? 16 + d.questions.length * 4 : 9, color: asked ? outcomeColor(outcome(d.questions)) : '#cbd5e1',
        border: asked ? 2 : 0,
      } }
    }),
    ...edges.map((e, i) => ({ data: { id: `d${i}`, source: e.src, target: e.dst, kind: e.kind, width: 1 } })),
  ]
}

function Panel({ selection, graph, data }) {
  if (!selection) {
    return (
      <div className="card muted p-4 text-sm">
        Click a node to see its definitions and questions. Colour shows the share of its questions answered OK
        (green = all, red = none); grey nodes had no questions. Outlined nodes were sampled.
      </div>
    )
  }
  if (selection.kind === 'module') {
    const m = graph.modules.find((x) => x.id === selection.id)
    const asked = m.defs.filter((d) => d.questions.length)
    return (
      <div className="card p-4 text-sm">
        <div className="font-mono font-semibold">{m.name}</div>
        <div className="muted text-xs">{m.path} · {m.lines} lines</div>
        <div className="mt-3 grid grid-cols-3 gap-2 text-center">
          <div><div className="tabular text-lg font-semibold">{m.eligible_defs}</div><div className="muted text-xs">definitions</div></div>
          <div><div className="tabular text-lg font-semibold">{m.questions.length}</div><div className="muted text-xs">questions</div></div>
          <div><div className="tabular text-lg font-semibold">{pct(m.answer_ok)}</div><div className="muted text-xs">answer OK</div></div>
        </div>
        <ul className="mt-3 max-h-80 space-y-2 overflow-y-auto">
          {asked.map((d) => <DefRow key={d.id} d={d} data={data} />)}
          {!asked.length && <li className="muted text-xs">No question was sampled from this module.</li>}
        </ul>
      </div>
    )
  }
  const d = graph.modules.flatMap((m) => m.defs).find((x) => x.id === selection.id)
  const name = (id) => id.split(':')[1]?.split('.').slice(-2).join('.')
  const callers = graph.def_edges.filter((e) => e.dst === d.id)
  const callees = graph.def_edges.filter((e) => e.src === d.id)
  return (
    <div className="card p-4 text-sm">
      <DefRow d={d} data={data} />
      {d.signature && <div className="mt-2 break-all font-mono text-xs">{d.name.split('.').pop()}{d.signature}</div>}
      {d.docstring && <p className="muted mt-1 text-xs">{d.docstring}</p>}
      <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
        <div><div className="font-medium">Called / inherited by</div>
          {callers.slice(0, 8).map((e) => <div key={e.src} className="muted truncate font-mono">{name(e.src)}</div>)}
          {!callers.length && <div className="muted">–</div>}</div>
        <div><div className="font-medium">Calls / inherits</div>
          {callees.slice(0, 8).map((e) => <div key={e.dst} className="muted truncate font-mono">{name(e.dst)}</div>)}
          {!callees.length && <div className="muted">–</div>}</div>
      </div>
    </div>
  )
}

function DefRow({ d, data }) {
  return (
    <li className="list-none">
      <div className="flex items-baseline gap-2">
        <span className="truncate font-mono text-xs font-medium">{d.name}</span>
        <span className="muted shrink-0 text-xs">{d.kind} · {d.start_line}–{d.end_line}</span>
      </div>
      {d.questions.map((qid) => {
        const q = data.byId[qid]
        return (
          <button key={qid} onClick={() => go(`questions/${qid}`)}
            className="mt-1 flex w-full items-start gap-2 rounded-md px-1.5 py-1 text-left text-xs hover:bg-slate-50 dark:hover:bg-slate-800">
            {q.full?.answer_ok == null ? <Badge>not judged</Badge>
              : q.full.answer_ok ? <Badge color="green">OK</Badge> : <Badge color="red">wrong</Badge>}
            <span className="line-clamp-2">{q.question}</span>
          </button>
        )
      })}
    </li>
  )
}

export default function Graph({ data }) {
  const ref = useRef(null)
  const [mode, setMode] = useState('modules')
  const [selection, setSelection] = useState(null)
  const elements = useMemo(() => buildElements(mode, data.graph, data), [mode, data])
  const cov = data.meta.sample?.coverage

  useEffect(() => {
    const fg = dark() ? '#e2e8f0' : '#1e293b'
    const cy = cytoscape({
      container: ref.current,
      elements,
      wheelSensitivity: 0.25,
      style: [
        { selector: 'node', style: {
          'background-color': 'data(color)', width: 'data(size)', height: 'data(size)',
          label: 'data(label)', 'font-size': mode === 'modules' ? 10 : 8, color: fg, 'text-valign': 'bottom',
          'text-margin-y': 3, 'border-width': 'data(border)', 'border-color': fg, 'text-outline-width': 0,
          'min-zoomed-font-size': 7,
        } },
        { selector: 'node:selected', style: { 'border-width': 4, 'border-color': '#0ea5e9' } },
        { selector: 'edge', style: {
          width: 'data(width)', 'line-color': dark() ? '#475569' : '#cbd5e1', 'curve-style': 'bezier',
          'target-arrow-shape': 'triangle', 'target-arrow-color': dark() ? '#475569' : '#cbd5e1', 'arrow-scale': 0.6,
        } },
        { selector: 'edge[kind = "inherits"]', style: { 'line-color': '#f59e0b', 'target-arrow-color': '#f59e0b', 'line-style': 'dashed' } },
      ],
      layout: { name: 'cose', animate: false, nodeRepulsion: () => (mode === 'modules' ? 9000 : 5000),
        idealEdgeLength: () => (mode === 'modules' ? 70 : 40), padding: 20, randomize: false },
    })
    cy.on('tap', 'node', (e) => setSelection({ id: e.target.id(), kind: e.target.data('kind') === 'module' ? 'module' : 'def' }))
    cy.on('tap', (e) => { if (e.target === cy) setSelection(null) })
    return () => cy.destroy()
  }, [elements, mode])

  const tab = (m, label) => (
    <button onClick={() => { setMode(m); setSelection(null) }}
      className={`rounded-md px-3 py-1.5 text-sm ${mode === m ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-900' : 'hover:bg-slate-100 dark:hover:bg-slate-800'}`}>
      {label}
    </button>
  )

  return (
    <Section title="The repo graph and what was sampled"
      subtitle={`Built by an AST walk of ${data.meta.repo}: ${data.meta.graph?.nodes ? Object.values(data.meta.graph.nodes).reduce((a, b) => a + b, 0) : '?'} nodes, ${Math.round((data.meta.graph?.call_resolution_rate ?? 0) * 100)}% of in-repo calls resolved. Questions were sampled across folders and kinds${cov ? `; ${cov.strata.covered === cov.strata.eligible ? 'every' : `${cov.strata.covered} of ${cov.strata.eligible}`} stratum got at least one question (${cov.strata.covered}/${cov.strata.eligible}), touching ${cov.files.touched} of ${cov.files.eligible} files` : ''}.`}
      right={<div className="flex gap-1 rounded-lg border border-slate-200 p-1 dark:border-slate-800">{tab('modules', 'Modules')}{tab('defs', 'Definitions')}</div>}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="card relative h-[34rem] overflow-hidden lg:h-[40rem]">
          <div ref={ref} className="absolute inset-0" aria-label="Interactive repo graph" />
          <div className="muted pointer-events-none absolute bottom-2 left-3 text-xs">
            {mode === 'modules' ? 'Arrows: imports · size: number of definitions' : 'Grey arrows: calls · orange dashed: inherits · small grey: not sampled'} · scroll to zoom, drag to pan
          </div>
        </div>
        <Panel selection={selection} graph={data.graph} data={data} />
      </div>
    </Section>
  )
}
