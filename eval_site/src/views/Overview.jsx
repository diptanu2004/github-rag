import { Bar, Section, Stat, Table } from '../components/ui'
import { ci, num, pct, STYLE_NAMES, TYPE_NAMES } from '../format'
import { go } from '../data'

function splitByRetrieval(questions) {
  const groups = { ok: [], missed: [] }
  for (const q of questions) {
    if (!q.full?.judged) continue
    groups[q.retrieval?.ctx_full ? 'ok' : 'missed'].push(q)
  }
  const mean = (xs, f) => {
    const v = xs.map(f).filter((x) => x != null)
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null
  }
  return Object.fromEntries(Object.entries(groups).map(([k, xs]) => [k, {
    n: xs.length,
    answer_ok: mean(xs, (q) => q.full.answer_ok),
    correct: mean(xs, (q) => q.full.correct),
    faithfulness: mean(xs, (q) => q.full.faithfulness),
    refusal: mean(xs, (q) => q.full.refusal),
  }]))
}

export default function Overview({ data }) {
  const { meta, reports, questions } = data
  const R = reports.retrieval
  const F = reports.full
  // A bundle from an answer-only or stopped run has few or no judged metrics.
  const fo = F.overall || {}
  const ro = R.overall || {}
  const rh = R.by?.hops || {}
  const fh = F.by?.hops || {}
  const att = F.attribution || {}
  const split = splitByRetrieval(questions)
  const cell = (k) => att[k] ?? 0
  const retrievalWrong = cell('retrieval missed, answer wrong')
  const generationWrong = cell('retrieval ok, answer wrong')
  const verdict = !att.judged ? 'No answers were judged in this run.'
    : retrievalWrong > generationWrong ? 'Retrieval is the bottleneck.'
      : generationWrong > retrievalWrong ? 'Generation is the bottleneck.'
        : 'Retrieval and generation cause wrong answers about equally.'
  const refusal = fo.refusal?.mean

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
          How well does the RAG pipeline answer questions about <span className="font-mono">{meta.repo}</span>?
        </h1>
        <p className="muted mt-2 max-w-3xl text-sm sm:text-base">
          {meta.questions} questions ({meta.hops['1'] ?? 0} one-hop, {meta.hops['2'] ?? 0} two-hop), each grounded in
          code found by an AST walk of the repo at <span className="font-mono">{meta.commit.slice(0, 12)}</span>.
          Retrieval is scored by line overlap with that code; answers by an LLM judge whose labels are turned into
          scores in code.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Stat label="Answer OK" value={pct(fo.answer_ok?.mean)} tone="good"
          sub={`complete and correct · 95% CI ${ci(fo.answer_ok?.ci)}`} />
        <Stat label="Gold code in top 5" value={pct(ro['hit@5']?.mean)}
          sub={`hit@5 · CI ${ci(ro['hit@5']?.ci)}`} />
        <Stat label="MRR@20" value={num(ro.rr?.mean)} sub={`CI ${ci(ro.rr?.ci, false)}`} />
        <Stat label="Faithfulness" value={pct(fo.faithfulness?.mean)}
          sub="answer claims supported by the context" />
        <Stat label="Two-hop: all gold in top 5" value={pct(R.two_hop?.['full@5']?.mean)} tone="bad"
          sub="both pieces of code retrieved" />
      </div>

      <Section title="One-hop vs two-hop"
        subtitle="Two-hop questions need two pieces of code (a function and what it calls, a class and its base). Retrieval almost always finds the first and often misses the second.">
        <Table head={['', 'One-hop', 'Two-hop', 'All']} rows={[
          ['Questions', rh['1']?.n, rh['2']?.n, R.questions],
          ['Hit@1', pct(rh['1']?.['hit@1']), pct(rh['2']?.['hit@1']), pct(ro['hit@1']?.mean)],
          ['Hit@5 (any gold code in top 5)', pct(rh['1']?.['hit@5']), pct(rh['2']?.['hit@5']), pct(ro['hit@5']?.mean)],
          ['MRR@20', num(rh['1']?.rr), num(rh['2']?.rr), num(ro.rr?.mean)],
          [<b key="f">All gold code in top 5</b>, pct(rh['1']?.['full@5']), <b key="t" className="text-rose-600 dark:text-rose-400">{pct(rh['2']?.['full@5'])}</b>, pct(ro['full@5']?.mean)],
          ['All gold code in the LLM context', pct(fh['1']?.ctx_full), pct(fh['2']?.ctx_full), pct(fo.ctx_full?.mean)],
          ['Answer OK', pct(fh['1']?.answer_ok), pct(fh['2']?.answer_ok), pct(fo.answer_ok?.mean)],
          ['Completeness', pct(fh['1']?.completeness), pct(fh['2']?.completeness), pct(fo.completeness?.mean)],
          ['Correct', pct(fh['1']?.correct), pct(fh['2']?.correct), pct(fo.correct?.mean)],
        ]} />
      </Section>

      <Section title="Where wrong answers come from"
        subtitle="Each judged answer, split by whether retrieval put all the gold code into the context the model saw.">
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="card overflow-hidden">
            <table className="w-full text-sm">
              <thead><tr className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">
                <th className="p-3 text-left font-medium" /><th className="p-3 font-medium">Answer OK</th><th className="p-3 font-medium">Answer wrong</th>
              </tr></thead>
              <tbody>
                <tr className="border-t border-slate-100 dark:border-slate-800">
                  <th className="p-3 text-left font-medium">All gold code in context</th>
                  <td className="tabular bg-emerald-500/10 p-3 text-center text-2xl font-semibold">{cell('retrieval ok, answer ok')}</td>
                  <td className="tabular bg-amber-500/10 p-3 text-center text-2xl font-semibold" title="generation failures">{cell('retrieval ok, answer wrong')}</td>
                </tr>
                <tr className="border-t border-slate-100 dark:border-slate-800">
                  <th className="p-3 text-left font-medium">Gold code missing</th>
                  <td className="tabular p-3 text-center text-2xl font-semibold">{cell('retrieval missed, answer ok')}</td>
                  <td className="tabular bg-rose-500/10 p-3 text-center text-2xl font-semibold" title="retrieval failures">{cell('retrieval missed, answer wrong')}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="card p-4 text-sm">
            <p className="font-medium">{verdict}</p>
            <ul className="muted mt-2 space-y-1.5">
              <li>With all the gold code in context ({split.ok.n} answers): <b className="text-slate-900 dark:text-white">{pct(split.ok.answer_ok)}</b> answer OK, {pct(split.ok.correct)} correct, {pct(split.ok.faithfulness)} faithful.</li>
              <li>Without it ({split.missed.n}): <b className="text-rose-600 dark:text-rose-400">{pct(split.missed.answer_ok)}</b> answer OK, faithfulness {pct(split.missed.faithfulness)}
                {split.missed.faithfulness != null && split.ok.faithfulness != null && split.missed.faithfulness < split.ok.faithfulness - 0.1
                  ? ': the model fills gaps from its own knowledge.' : '.'}</li>
              {refusal != null && (
                <li>Refusals: {pct(refusal)}.{refusal === 0 && split.missed.n > 0
                  ? ' The model never said it didn’t know, even when the code it needed was missing.' : ''}</li>
              )}
            </ul>
            <button onClick={() => go('questions?outcome=wrong')} className="mt-3 text-sm font-medium text-sky-600 hover:underline dark:text-sky-400">
              Browse the wrong answers →
            </button>
          </div>
        </div>
      </Section>

      <div className="mt-8 grid gap-x-6 gap-y-8 lg:grid-cols-2">
        <Section title="By question type" className="">
          <div className="card divide-y divide-slate-100 p-1 dark:divide-slate-800">
            {Object.entries(F.by?.type || {}).map(([t, r]) => (
              <div key={t} className="grid grid-cols-[9rem_1fr_3rem] items-center gap-3 px-3 py-2 text-sm">
                <span>{TYPE_NAMES[t] || t} <span className="muted text-xs">({r.n})</span></span>
                <div className="space-y-1">
                  <Bar value={r.answer_ok} color="bg-emerald-500" />
                  <Bar value={r.ctx_full} color="bg-sky-500" />
                </div>
                <span className="tabular text-right text-xs">{pct(r.answer_ok)}<br /><span className="muted">{pct(r.ctx_full)}</span></span>
              </div>
            ))}
            <Legend />
          </div>
        </Section>
        <Section title="By question style" className="">
          <div className="card divide-y divide-slate-100 p-1 dark:divide-slate-800">
            {Object.entries(F.by?.style || {}).map(([s, r]) => (
              <div key={s} className="grid grid-cols-[9rem_1fr_3rem] items-center gap-3 px-3 py-2 text-sm">
                <span>{STYLE_NAMES[s] || s} <span className="muted text-xs">({r.n})</span></span>
                <div className="space-y-1">
                  <Bar value={r.answer_ok} color="bg-emerald-500" />
                  <Bar value={r.ctx_full} color="bg-sky-500" />
                </div>
                <span className="tabular text-right text-xs">{pct(r.answer_ok)}<br /><span className="muted">{pct(r.ctx_full)}</span></span>
              </div>
            ))}
            <Legend />
          </div>
        </Section>
      </div>

      <Section title="Retrieval metrics" subtitle="Top 20 chunks from the vector store; 95% bootstrap intervals; weighted = repo-weighted by sampling stratum.">
        <Table head={['Metric', 'Mean', '95% CI', 'Weighted']} rows={
          [['hit@1', 'Hit@1'], ['hit@3', 'Hit@3'], ['hit@5', 'Hit@5'], ['hit@10', 'Hit@10'], ['hit@20', 'Hit@20'],
            ['rr', 'MRR@20'], ['file_recall@5', 'File recall@5'], ['full@5', 'All gold spans in top 5'],
            ['full@20', 'All gold spans in top 20'], ['ctx_hit', 'Any gold code in LLM context'],
            ['ctx_full', 'All gold code in LLM context'], ['fact_coverage', 'Key-fact lines in LLM context']]
            .filter(([k]) => ro[k])
            .map(([k, label]) => [label, k === 'rr' ? num(ro[k].mean) : pct(ro[k].mean, 1),
              ro[k].ci ? ci(ro[k].ci, k !== 'rr') : '', k === 'rr' ? num(ro[k].weighted) : pct(ro[k].weighted, 1)])
        } />
      </Section>

      <p className="muted mt-8 text-xs">
        Caveats: the judge has not yet been calibrated against hand labels; the questions were written by the same model
        family that answered them; a hit on a large class counts if any part of it is retrieved (key-fact line coverage is
        the stricter view). Answerer: <span className="font-mono">{meta.full_run.answerer}</span>; judge:{' '}
        <span className="font-mono">{meta.full_run.judge}</span>.
      </p>
    </div>
  )
}

function Legend() {
  return (
    <div className="muted flex gap-4 px-3 py-2 text-xs">
      <span className="flex items-center gap-1.5"><span className="h-2 w-3 rounded-sm bg-emerald-500" />answer OK</span>
      <span className="flex items-center gap-1.5"><span className="h-2 w-3 rounded-sm bg-sky-500" />all gold code in context</span>
    </div>
  )
}
