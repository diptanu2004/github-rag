import { lazy, Suspense } from 'react'
import { useData, useRoute } from './data'
import HowItWorks from './views/HowItWorks'
import Overview from './views/Overview'
import Questions from './views/Questions'

// Cytoscape is most of the bundle; load it only for the graph page.
const Graph = lazy(() => import('./views/Graph'))

const PAGES = [
  ['overview', 'Results'],
  ['questions', 'Questions'],
  ['graph', 'Repo graph'],
  ['how', 'How it works'],
]

export default function App() {
  const { loading, error, data } = useData()
  const route = useRoute()
  const page = PAGES.some(([p]) => p === route.page) ? route.page : 'overview'

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/85 backdrop-blur dark:border-slate-800 dark:bg-slate-950/85">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <a href="#/overview" className="flex items-center gap-2 font-semibold tracking-tight">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-slate-900 text-xs text-white dark:bg-white dark:text-slate-900">RIE</span>
            Eval Harness
          </a>
          <nav className="-mx-1 flex gap-1 overflow-x-auto text-sm">
            {PAGES.map(([p, label]) => (
              <a key={p} href={`#/${p}`}
                className={`whitespace-nowrap rounded-md px-3 py-1.5 ${page === p
                  ? 'bg-slate-100 font-medium text-slate-900 dark:bg-slate-800 dark:text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'}`}>
                {label}
              </a>
            ))}
          </nav>
          {data && (
            <span className="muted ml-auto hidden font-mono text-xs md:block">
              {data.meta.repo} @ {data.meta.commit.slice(0, 12)}
            </span>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:py-8">
        {loading && <p className="muted">Loading results…</p>}
        {error && (
          <div className="card p-4 text-sm">
            <p className="font-medium">Couldn’t load the results bundle.</p>
            <p className="muted mt-1">{error}. Run <code className="font-mono">rie_eval export</code> to create <code className="font-mono">public/data/</code>.</p>
          </div>
        )}
        {data && page === 'overview' && <Overview data={data} />}
        {data && page === 'questions' && <Questions data={data} id={route.id} params={route.params} />}
        {data && page === 'graph' && (
          <Suspense fallback={<p className="muted">Loading the graph…</p>}><Graph data={data} /></Suspense>
        )}
        {data && page === 'how' && <HowItWorks data={data} />}
      </main>
    </div>
  )
}
