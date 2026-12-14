import React, { useEffect, useState } from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { api } from './api.js'
import Chat from './pages/Chat.jsx'
import Compare from './pages/Compare.jsx'
import './styles.css'

// Short facts shown on each model pill (parameter count + approximate download size).
const MODEL_HINTS = {
  'qwen2.5:3b': '3B params · ~2 GB',
  'gemma3:4b': '4B params · ~3.3 GB',
  'granite3.1-dense:2b': '2B params · ~1.6 GB',
}
const DOT_COLORS = ['#8b5cf6', '#06b6d4', '#f59e0b', '#ec4899', '#10b981']

function Sidebar({ models, model, setModel, recent, onRecent, onNewChat }) {
  const onChat = useLocation().pathname === '/'
  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark">🎓</span>
        <div>
          <div className="brand-title">Kristu Assist</div>
          <div className="brand-sub">Your CHRIST handbook buddy</div>
        </div>
      </div>

      <button className="new-chat" onClick={onNewChat}>＋ New chat</button>

      <nav>
        <NavLink to="/" end>💬 Chat</NavLink>
        <NavLink to="/compare">📊 Compare models</NavLink>
      </nav>

      {onChat && (
        <>
          <div className="side-heading">Model</div>
          <div className="pills">
            {models.map((m, i) => (
              <button
                key={m.id}
                type="button"
                className={`pill${m.id === model ? ' selected' : ''}`}
                disabled={!m.installed}
                onClick={() => setModel(m.id)}
                title={m.installed ? `Answer with ${m.label}` : 'Not downloaded yet: run  ollama pull ' + m.id}
              >
                <span className="pill-dot" style={{ background: DOT_COLORS[i % DOT_COLORS.length] }} />
                <span className="pill-text">
                  <span className="pill-name">{m.label}</span>
                  <span className="pill-sub">
                    {m.installed ? `${m.vendor} · ${MODEL_HINTS[m.id] || 'installed'}` : `${m.vendor} · not installed yet`}
                  </span>
                </span>
              </button>
            ))}
          </div>

          {recent.length > 0 && (
            <>
              <div className="side-heading">Recent questions</div>
              <ul className="recent">
                {recent.map((q) => (
                  <li key={q}><button type="button" onClick={() => onRecent(q)} title={q}>{q}</button></li>
                ))}
              </ul>
            </>
          )}
        </>
      )}

      <div className="side-foot">Answers come only from the CHRIST Handbook 2026-27 · runs locally</div>
    </aside>
  )
}

function Shell() {
  const navigate = useNavigate()
  const [models, setModels] = useState([])
  const [model, setModel] = useState('')
  const [loadError, setLoadError] = useState('')
  const [recent, setRecent] = useState([])
  const [prefill, setPrefill] = useState('')
  const [chatKey, setChatKey] = useState(0)

  // Load the model list, then re-check every 15 s so models that finish downloading light up.
  useEffect(() => {
    let first = true
    const load = () => api.models()
      .then((d) => {
        setModels(d.models)
        if (first) { setModel(d.default); first = false }
        setLoadError('')
      })
      .catch((e) => setLoadError(`Backend not reachable (${e.message}). Is uvicorn running on :8010?`))
    load()
    const id = setInterval(load, 15000)
    return () => clearInterval(id)
  }, [])

  const asked = (q) => setRecent((r) => [q, ...r.filter((x) => x !== q)].slice(0, 8))
  const newChat = () => { setChatKey((k) => k + 1); navigate('/') }
  const reuse = (q) => { navigate('/'); setPrefill(q) }

  return (
    <div className="shell">
      <Sidebar models={models} model={model} setModel={setModel}
               recent={recent} onRecent={reuse} onNewChat={newChat} />
      <div className="content">
        <Routes>
          <Route path="/" element={
            <Chat key={chatKey} models={models} model={model} loadError={loadError}
                  onAsked={asked} prefill={prefill} clearPrefill={() => setPrefill('')} />
          } />
          <Route path="/compare" element={<Compare />} />
        </Routes>
      </div>
    </div>
  )
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <BrowserRouter><Shell /></BrowserRouter>
)
