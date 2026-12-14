import { useEffect, useRef, useState } from 'react'
import { api, pageLabel, secs } from '../api.js'

const SUGGESTIONS = [
  'What attendance do I need to write the end semester exam?',
  'How many times can I renew a library book?',
  'What is the fine for returning a library book late?',
  'Does applying for a fee concession guarantee that I will get it?',
  'What is the dress code for students on campus?',
]

// Light formatting for model output: **bold** and line breaks. Text is escaped by React.
function AnswerText({ text }) {
  return (
    <div className="answer-text">
      {text.split('\n').map((line, i) => (
        <p key={i}>
          {line.split(/(\*\*[^*]+\*\*)/g).map((part, j) =>
            part.startsWith('**') && part.endsWith('**')
              ? <strong key={j}>{part.slice(2, -2)}</strong>
              : part)}
        </p>
      ))}
    </div>
  )
}

// "9. Assessment and Promotion Policy › 9.1. Grading" -> "Assessment and Promotion Policy"
const shortSection = (s) => (s || 'Handbook').split(' › ')[0].replace(/^\d+\.\s*/, '')

// Citation chips: one per retrieved handbook passage. Click a chip to read that passage.
function Sources({ sources }) {
  const [open, setOpen] = useState(null)
  const s = open != null ? sources[open] : null
  return (
    <div className="sources">
      <div className="cite-label">Sources · tap to read the handbook passage</div>
      <div className="cite-chips">
        {sources.map((src, i) => (
          <button
            type="button"
            key={src.id}
            className={`cite${open === i ? ' active' : ''}`}
            onClick={() => setOpen(open === i ? null : i)}
            title={src.section}
          >
            <span className="cite-num">{i + 1}</span>
            <span className="cite-page">{src.printed_page ? `p.${src.printed_page}` : `PDF p.${src.pdf_page}`}</span>
            <span className="cite-section">{shortSection(src.section)}</span>
          </button>
        ))}
      </div>
      {s && (
        <div className="cite-panel">
          <div className="cite-panel-head">
            <span className="cite-panel-title">{s.section}</span>
            <span className="muted small">{pageLabel(s)} · sim {s.score.toFixed(2)}</span>
            <button type="button" className="cite-close" onClick={() => setOpen(null)} aria-label="Close">✕</button>
          </div>
          <pre className="source-body">{s.content}</pre>
        </div>
      )}
    </div>
  )
}

function ResultCard({ r, label }) {
  if (r.error) {
    return (
      <div className="card error">
        <div className="card-model">{label}</div>
        <p>⚠️ {r.error}</p>
      </div>
    )
  }
  return (
    <div className="card">
      <div className="card-head">
        <span className="card-model">{label}</span>
        {r.refused && <span className="badge warn">refused: not in handbook</span>}
      </div>
      <AnswerText text={r.answer} />
      <div className="metrics">
        <span title="retrieval + generation"><b>{secs(r.latency_ms)}</b> latency</span>
        {r.load_ms > 300 && <span title="model swapped into memory">incl. {secs(r.load_ms)} model load</span>}
        <span>{r.retrieval_ms} ms retrieval</span>
        <span><b>{r.prompt_tokens}</b> prompt tok</span>
        <span><b>{r.completion_tokens}</b> answer tok</span>
        {r.tokens_per_s && <span>{r.tokens_per_s} tok/s</span>}
      </div>
      <Sources sources={r.sources} />
    </div>
  )
}

function Pending({ label }) {
  const [t, setT] = useState(0)
  useEffect(() => {
    const start = Date.now()
    const id = setInterval(() => setT(Date.now() - start), 100)
    return () => clearInterval(id)
  }, [])
  return (
    <div className="card pending">
      <span className="card-model">{label}</span>
      <span className="spinner" /> thinking… {secs(t)}
    </div>
  )
}

// Models, the selected model and the recent-question list live in the app shell (sidebar).
export default function Chat({ models, model, loadError, onAsked, prefill, clearPrefill }) {
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState([]) // {question, results: {modelId: result|null}}
  const [busy, setBusy] = useState(false)
  const bottom = useRef(null)

  // A question clicked in the sidebar's "Recent" list lands in the input box.
  useEffect(() => {
    if (prefill) { setQuestion(prefill); clearPrefill() }
  }, [prefill])

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }) }, [turns])

  const labelOf = (id) => {
    const m = models.find((x) => x.id === id)
    return m ? `${m.label} · ${m.vendor}` : id
  }

  // Ask one or more models, one after another (Ollama holds one model in memory at a time).
  async function ask(targets, q = question) {
    q = q.trim()
    if (!q || busy) return
    setBusy(true)
    setQuestion('')
    onAsked(q)
    const index = turns.length
    setTurns((t) => [...t, { question: q, results: Object.fromEntries(targets.map((m) => [m, null])) }])
    for (const m of targets) {
      let result
      try {
        result = await api.chat(q, m)
      } catch (e) {
        result = { error: e.message }
      }
      setTurns((t) => t.map((turn, i) =>
        i === index ? { ...turn, results: { ...turn.results, [m]: result } } : turn))
    }
    setBusy(false)
  }

  const onSubmit = (e) => { e.preventDefault(); ask([model]) }

  return (
    <main className="chat">
      {loadError && <div className="banner error">{loadError}</div>}

      <div className="thread">
        {turns.length === 0 && (
          <div className="empty">
            <h2>Hi! What do you want to know about CHRIST? 🎓</h2>
            <p>Answers come only from the 2026-27 Handbook, with the section and page they came from.</p>
            <div className="chips">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="chip" onClick={() => setQuestion(s)}>{s}</button>
              ))}
            </div>
          </div>
        )}

        {turns.map((turn, i) => {
          const ids = Object.keys(turn.results)
          return (
            <section className="turn" key={i}>
              <div className="bubble">{turn.question}</div>
              <div className={ids.length > 1 ? 'results grid' : 'results'}>
                {ids.map((m) => turn.results[m]
                  ? <ResultCard key={m} r={turn.results[m]} label={labelOf(m)} />
                  : <Pending key={m} label={labelOf(m)} />)}
              </div>
            </section>
          )
        })}
        <div ref={bottom} />
      </div>

      <form className="composer" onSubmit={onSubmit}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about the handbook…"
          disabled={busy}
          autoFocus
        />
        <button type="submit" disabled={busy || !question.trim()}>Ask</button>
        <button
          type="button"
          className="secondary"
          disabled={busy || !question.trim()}
          onClick={() => ask(models.filter((m) => m.installed).map((m) => m.id))}
          title="Same question, same retrieved chunks, answered by each model in turn"
        >
          Ask all {models.filter((m) => m.installed).length || models.length}
        </button>
      </form>
    </main>
  )
}
