export const pct = (v, digits = 0) => (v == null ? '–' : `${(v * 100).toFixed(digits)}%`)
export const num = (v, digits = 2) => (v == null ? '–' : Number(v).toFixed(digits))
export const ci = (c, asPct = true) => (!c ? '' : asPct ? `${pct(c[0])}–${pct(c[1])}` : `${num(c[0])}–${num(c[1])}`)
export const lines = (s) => `${s.path}:${s.start_line}–${s.end_line}`
export const short = (path) => path.split('/').slice(-2).join('/')

export const TYPE_NAMES = {
  function: 'Function', method: 'Method', class: 'Class',
  calls: 'Call (2-hop)', inherits: 'Inheritance (2-hop)', reexport: 'Re-export (2-hop)', mentions: 'Doc mention (2-hop)',
}
export const STYLE_NAMES = { named: 'Names the symbol', behavioural: 'Describes behaviour', two_hop: 'Two-hop' }
