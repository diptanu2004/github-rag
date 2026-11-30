import { Section } from '../components/ui'

const STAGES = [
  ['Repo graph', 'An AST walk turns the repo into modules, classes, functions, methods and doc sections, each with a file, line span and text hash, linked by contains / imports / inherits / calls / mentions edges. Calls are resolved statically only; unresolved ones are counted, never guessed.'],
  ['Sampling', 'Seeded and deterministic. Items are spread across folder × kind with quotas ∝ √size, penalties for repeating a file or a graph neighbour, and per-node and per-file caps. Two-hop items (a call, a base class, a re-export, a doc mention) need two pieces of code. Ranked backups replace rejected items.'],
  ['Question generation', 'A generator LLM writes a question and 2–4 key facts citing lines. Code checks format, grounding, two-hop coverage, name leaks and ambiguity. A checker LLM answers from the gold code (and, for two-hop, from the first piece alone, which must fail); a judge LLM confirms the facts and the question’s quality.'],
  ['Retrieval evaluation', 'The backend’s own retrieval and merge steps answer each question. A hit is a retrieved chunk from the gold file whose lines overlap the gold span, so chunking changes are compared fairly.'],
  ['Full-pipeline evaluation', 'The backend’s own generation step writes the answer (only the model is swapped). One judge call labels each key fact and claim; every score is computed in code from those labels, and each wrong answer is attributed to retrieval or generation.'],
]

const DECISIONS = [
  ['Ground truth from code, not LLMs', 'Gold answers are AST spans. LLMs only phrase questions and label answers; every number is computed in code.'],
  ['Two-hop questions', 'They test what vector search can’t do on its own: follow a call or an inheritance link to a second piece of code.'],
  ['Different model families', 'The judge comes from a different family than the model it grades, to avoid self-preference.'],
  ['Pinned and checked', 'Runs refuse a golden set from another commit, spot-check the index against the checkout, and hash every gold span.'],
  ['Three LLM providers', 'Groq, Gemini, or a vLLM server on a Kaggle T4 x2 behind a Cloudflare tunnel (cached build, auto-shutdown). All replies are cached, so interrupted runs resume.'],
]

const METRICS = [
  ['Hit@k', 'Some gold code is among the top k retrieved chunks (k = 1, 3, 5, 10, 20).'],
  ['MRR@20', 'Mean of 1 / rank of the first chunk that hits gold code.'],
  ['All gold spans in top k', 'Every piece of gold code is retrieved: the two-hop test.'],
  ['All gold code in context', 'Every piece reached the context the answering LLM saw (after ranking, de-duplication and the token budget).'],
  ['Key-fact coverage', 'Share of the key facts’ exact lines that reached the context: stricter than a hit on a large class.'],
  ['Completeness', 'Key facts the answer states (1), states partly (½) or misses / contradicts (0), averaged.'],
  ['Correct', 'No key fact contradicted and no claim refuted by the gold code.'],
  ['Faithfulness', 'Share of the answer’s claims that the context supports.'],
  ['Answer OK', 'Completeness ≥ 75% and correct.'],
  ['Weighted', 'Means re-weighted by sampling stratum, so the score reflects the whole repo rather than the sample mix.'],
]

export default function HowItWorks({ data }) {
  return (
    <div className="max-w-4xl">
      <h1 className="text-2xl font-semibold tracking-tight">How the evaluation harness works</h1>
      <p className="muted mt-2">
        Code decides what is true; LLMs only phrase the questions and grade the answers. Every gold answer is a file and line
        range taken from the repo’s AST, and every metric is computed in code.
      </p>

      <Section title="Stages">
        <ol className="relative space-y-3 border-l border-slate-200 pl-6 dark:border-slate-800">
          {STAGES.map(([name, text], i) => (
            <li key={name} className="card relative p-4">
              <span className="absolute -left-[2.15rem] top-4 flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white dark:bg-white dark:text-slate-900">{i + 1}</span>
              <div className="font-medium">{name}</div>
              <p className="muted mt-1 text-sm">{text}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Key decisions">
        <div className="grid gap-3 sm:grid-cols-2">
          {DECISIONS.map(([name, text]) => (
            <div key={name} className="card p-4">
              <div className="font-medium">{name}</div>
              <p className="muted mt-1 text-sm">{text}</p>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Metrics">
        <dl className="card divide-y divide-slate-100 dark:divide-slate-800">
          {METRICS.map(([name, text]) => (
            <div key={name} className="grid gap-1 px-4 py-2.5 text-sm sm:grid-cols-[13rem_1fr]">
              <dt className="font-medium">{name}</dt>
              <dd className="muted">{text}</dd>
            </div>
          ))}
        </dl>
      </Section>

      <Section title="This run">
        <div className="card p-4 text-sm">
          <dl className="grid gap-x-6 gap-y-1.5 sm:grid-cols-[11rem_1fr]">
            <dt className="muted">Repository</dt><dd className="font-mono">{data.meta.repo} @ {data.meta.commit.slice(0, 12)}{data.meta.subdir ? ` (${data.meta.subdir}/)` : ''}</dd>
            <dt className="muted">Questions written by</dt><dd className="font-mono">{data.meta.generator}</dd>
            <dt className="muted">Checked / judged by</dt><dd className="font-mono">{data.meta.checker} · {data.meta.judge}</dd>
            <dt className="muted">Answers by</dt><dd className="font-mono">{data.meta.full_run.answerer}</dd>
            <dt className="muted">Answers judged by</dt><dd className="font-mono">{data.meta.full_run.judge}</dd>
            <dt className="muted">Sample</dt><dd>n = {data.meta.sample?.n}, seed {data.meta.sample?.seed}</dd>
          </dl>
        </div>
      </Section>
    </div>
  )
}
