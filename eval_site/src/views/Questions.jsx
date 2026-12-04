import { useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import CodeBlock from '../components/CodeBlock'
import { Badge, outcomeBadge, retrievalBadge, Section } from '../components/ui'
import { go } from '../data'
import { pct, short, STYLE_NAMES, TYPE_NAMES } from '../format'

// Answers are model output shaped by untrusted repo text. A markdown image
// would load by itself (a request to whatever host the text named), so images
// are shown as a note instead; links open without a referrer.
const ANSWER_COMPONENTS = {
  img: ({ alt }) => <span className="muted text-xs">[image not shown{alt ? `: ${alt}` : ''}]</span>,
  a: ({ href, children }) =>
    /^(https?:|mailto:)/i.test(href || '') ? (
      <a href={href} target="_blank" rel="noopener noreferrer nofollow" referrerPolicy="no-referrer">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
}

const LABEL_COLOR = { stated: 'green', partial: 'amber', missing: 'red', contradicted: 'red' }

function Filters({ f, set, types }) {
  const sel = 'rounded-md border border-slate-200 bg-white px-2 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-900'
  return (
    <div className="space-y-2">
      <input value={f.text} onChange={(e) => set({ ...f, text: e.target.value })} placeholder="Search questions, files…"
        className={`${sel} w-full`} aria-label="Search" />
      <div className="grid grid-cols-2 gap-2">
        <select className={sel} value={f.hops} onChange={(e) => set({ ...f, hops: e.target.value })} aria-label="Hops">
          <option value="">All hops</option><option value="1">One-hop</option><option value="2">Two-hop</option>
        </select>
        <select className={sel} value={f.type} onChange={(e) => set({ ...f, type: e.target.value })} aria-label="Type">
          <option value="">All types</option>
          {types.map((t) => <option key={t} value={t}>{TYPE_NAMES[t] || t}</option>)}
        </select>
        <select className={sel} value={f.outcome} onChange={(e) => set({ ...f, outcome: e.target.value })} aria-label="Answer">
          <option value="">All answers</option><option value="ok">Answer OK</option><option value="wrong">Answer wrong</option>
        </select>
        <select className={sel} value={f.retrieval} onChange={(e) => set({ ...f, retrieval: e.target.value })} aria-label="Retrieval">
          <option value="">All retrieval</option><option value="ok">All gold in context</option><option value="missed">Gold missing</option>
        </select>
      </div>
    </div>
  )
}

function matches(q, f) {
  if (f.hops && String(q.hops) !== f.hops) return false
  if (f.type && q.type !== f.type) return false
  if (f.outcome === 'ok' && q.full?.answer_ok !== 1) return false
  if (f.outcome === 'wrong' && q.full?.answer_ok !== 0) return false
  if (f.retrieval === 'ok' && !q.retrieval?.ctx_full) return false
  if (f.retrieval === 'missed' && q.retrieval?.ctx_full) return false
  if (f.text) {
    const t = f.text.toLowerCase()
    const hay = [q.question, ...q.gold.map((g) => g.path), q.label].join(' ').toLowerCase()
    if (!hay.includes(t)) return false
  }
  return true
}

function Detail({ q }) {
  const r = q.retrieval
  const full = q.full
  return (
    <article className="space-y-6">
      <div>
        <div className="flex flex-wrap gap-1.5">
          <Badge color="violet">{TYPE_NAMES[q.type] || q.type}</Badge>
          <Badge>{STYLE_NAMES[q.style] || q.style}</Badge>
          {q.difficulty && <Badge>{q.difficulty}</Badge>}
          {outcomeBadge(q)}{retrievalBadge(q)}
        </div>
        <h2 className="mt-3 text-lg font-semibold leading-snug">{q.question}</h2>
        {full && (
          <p className="muted mt-1 text-xs tabular">
            completeness {pct(full.completeness)} · correct {full.correct == null ? 'not judged' : full.correct ? 'yes' : 'no'} ·
            faithfulness {pct(full.faithfulness)} ·
            first gold hit at rank {r?.rank ?? 'none in top 20'}
          </p>
        )}
      </div>

      <div>
        <h3 className="mb-2 text-sm font-semibold">Key facts <span className="muted font-normal">· the judge’s label for the answer</span></h3>
        <ol className="space-y-1.5 text-sm">
          {q.key_facts.map((k, i) => (
            <li key={i} className="flex gap-2">
              <span className="muted tabular w-5 shrink-0 text-right">{i + 1}.</span>
              <span className="flex-1">{k.fact} <span className="muted font-mono text-xs">({short(k.path)}:{k.start_line}–{k.end_line})</span></span>
              {k.label && <Badge color={LABEL_COLOR[k.label]}>{k.label}</Badge>}
            </li>
          ))}
        </ol>
      </div>

      <div>
        <h3 className="mb-2 text-sm font-semibold">Gold code {q.gold.length > 1 && <span className="muted font-normal">· both pieces are needed</span>}</h3>
        <div className="space-y-3">{q.gold.map((g) => <CodeBlock key={`${g.path}${g.start_line}`} span={g} facts={q.key_facts} />)}</div>
      </div>

      {r && (
        <div>
          <h3 className="mb-2 text-sm font-semibold">
            Retrieved <span className="muted font-normal">· top 5 of 20{r.detected_file ? ` · filename filter on “${r.detected_file}”` : ''}</span>
          </h3>
          <div className="card divide-y divide-slate-100 text-sm dark:divide-slate-800">
            {r.top.map((c, i) => (
              <div key={i} className="flex items-center gap-3 px-3 py-1.5">
                <span className="muted tabular w-4">{i + 1}</span>
                <span className="flex-1 truncate font-mono text-xs">{c.path}:{c.start_line}–{c.end_line}
                  {c.symbol && <span className="muted"> · {c.symbol}</span>}</span>
                <span className="muted tabular text-xs">{c.score.toFixed(2)}</span>
                {c.hit ? <Badge color="green">gold</Badge> : <span className="w-[2.6rem]" />}
              </div>
            ))}
          </div>
          <p className="muted mt-2 text-xs">
            The LLM got {r.context.length} chunk{r.context.length === 1 ? '' : 's'} after ranking, de-duplication and the token
            budget; {r.context.filter((c) => c.hit).length} overlap the gold code.
          </p>
        </div>
      )}

      {full && (
        <div>
          <h3 className="mb-2 text-sm font-semibold">Answer</h3>
          <div className="card prose-answer max-h-[32rem] overflow-auto p-4 text-sm leading-relaxed">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={ANSWER_COMPONENTS}>{full.answer}</ReactMarkdown>
          </div>
        </div>
      )}

      {full?.claims?.length > 0 && (
        <div>
          <h3 className="mb-2 text-sm font-semibold">Claims the judge checked</h3>
          <div className="card divide-y divide-slate-100 text-sm dark:divide-slate-800">
            {full.claims.map((c, i) => (
              <div key={i} className="flex flex-wrap items-start gap-2 px-3 py-2">
                <span className="min-w-0 flex-1">{c.claim}</span>
                <Badge color={c.in_context ? 'green' : 'amber'}>{c.in_context ? 'in context' : 'not in context'}</Badge>
                <Badge color={c.correct === true ? 'green' : c.correct === false ? 'red' : 'slate'}>
                  {c.correct === true ? 'correct' : c.correct === false ? 'wrong' : 'not covered by gold'}
                </Badge>
              </div>
            ))}
          </div>
        </div>
      )}
    </article>
  )
}

export default function Questions({ data, id, params }) {
  const [f, setF] = useState({ text: '', hops: '', type: '', outcome: params.outcome || '', retrieval: params.retrieval || '' })
  const types = useMemo(() => [...new Set(data.questions.map((q) => q.type))].sort(), [data])
  const list = useMemo(() => data.questions.filter((q) => matches(q, f)), [data, f])
  const current = id ? data.byId[id] : null

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
      <aside className={current ? 'hidden lg:block' : ''}>
        <Filters f={f} set={setF} types={types} />
        <p className="muted my-2 text-xs">{list.length} of {data.questions.length} questions</p>
        <ul className="card max-h-[calc(100vh-14rem)] divide-y divide-slate-100 overflow-y-auto dark:divide-slate-800">
          {list.map((q) => (
            <li key={q.id}>
              <button onClick={() => go(`questions/${q.id}`)}
                className={`w-full px-3 py-2.5 text-left text-sm hover:bg-slate-50 dark:hover:bg-slate-800/60 ${q.id === id ? 'bg-sky-50 dark:bg-sky-950/50' : ''}`}>
                <span className="line-clamp-2">{q.question}</span>
                <span className="mt-1 flex flex-wrap gap-1">
                  <Badge color="violet">{TYPE_NAMES[q.type] || q.type}</Badge>{outcomeBadge(q)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <main className="min-w-0">
        {current ? (
          <>
            <button onClick={() => go('questions')} className="mb-3 text-sm text-sky-600 hover:underline lg:hidden dark:text-sky-400">← All questions</button>
            <Detail q={current} />
          </>
        ) : (
          <Section title="Pick a question"
            subtitle="Every question comes with the code that answers it, the key facts a complete answer must contain, what retrieval returned, the pipeline’s answer and the judge’s verdict.">
            <div className="card muted p-6 text-sm">Select a question from the list to see the details.</div>
          </Section>
        )}
      </main>
    </div>
  )
}
