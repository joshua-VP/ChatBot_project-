// Thin wrapper around the FastAPI backend (proxied at /api by Vite).

async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`)
  return body
}

export const api = {
  models: () => request('/models'),
  chat: (question, model) =>
    request('/chat', { method: 'POST', body: JSON.stringify({ question, model }) }),
  stats: (source = 'api') => request(`/stats?source=${source}`),
  evalLatest: () => request('/eval/latest'),
}

// Formatting helpers shared by both pages
export const secs = (ms) => (ms == null ? '–' : `${(ms / 1000).toFixed(1)}s`)
export const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`)
export const pageLabel = (s) =>
  s.printed_page ? `p.${s.printed_page} (PDF ${s.pdf_page})` : `PDF p.${s.pdf_page}`
