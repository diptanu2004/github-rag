import { useEffect, useState } from 'react'

const FILES = ['meta', 'reports', 'questions', 'graph']

// The bundle written by `rie_eval export` into public/data/.
export function useData() {
  const [state, setState] = useState({ loading: true, error: null, data: null })
  useEffect(() => {
    let cancelled = false
    Promise.all(FILES.map((f) => fetch(`data/${f}.json`).then((r) => {
      if (!r.ok) throw new Error(`data/${f}.json: HTTP ${r.status}`)
      return r.json()
    })))
      .then((parts) => {
        if (cancelled) return
        const data = Object.fromEntries(FILES.map((f, i) => [f, parts[i]]))
        data.byId = Object.fromEntries(data.questions.map((q) => [q.id, q]))
        setState({ loading: false, error: null, data })
      })
      .catch((e) => !cancelled && setState({ loading: false, error: e.message, data: null }))
    return () => { cancelled = true }
  }, [])
  return state
}

// Hash routes: #/overview, #/questions[?outcome=wrong], #/questions/<id>, #/graph, #/how
export function useRoute() {
  const parse = () => {
    const [path, query = ''] = (window.location.hash.replace(/^#\/?/, '') || 'overview').split('?')
    const parts = path.split('/')
    return { page: parts[0] || 'overview', id: parts[1] ? decodeURIComponent(parts[1]) : null,
      params: Object.fromEntries(new URLSearchParams(query)) }
  }
  const [route, setRoute] = useState(parse)
  useEffect(() => {
    const on = () => { setRoute(parse()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export const go = (path) => { window.location.hash = `#/${path}` }
