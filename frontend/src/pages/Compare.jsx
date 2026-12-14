import { Fragment, useEffect, useState } from 'react'
import { api, pct, secs } from '../api.js'

function Bar({ value, max = 1, kind = 'good' }) {
  const w = value == null ? 0 : Math.max(2, (value / max) * 100)
  return (
    <div className="bar">
      <div className={`bar-fill ${kind}`} style={{ width: `${w}%` }} />
    </div>
  )
}

// Score cell coloured by value: green >= 0.8, amber >= 0.5, red below
function Score({ v }) {
  if (v == null) return <td className="num muted">–</td>
  const cls = v >= 0.8 ? 'ok' : v >= 0.5 ? 'mid' : 'bad'
  return <td className={`num score ${cls}`}>{pct(v)}</td>
}

function SummaryTable({ data }) {
  const maxLatency = Math.max(...data.summary.map((s) => s.avg_latency_ms))
  return (
    <div className="table-wrap">
      <table className="compare">
        <thead>
          <tr>
            <th>#</th><th>Model</th><th>Quality</th><th>Faithfulness</th><th>Relevance</th>
            <th>Keyword recall</th><th>Refusal acc.</th><th>Retrieval hit@{data.top_k}</th>
            <th>Avg latency</th><th>p95</th><th>Tok/s</th><th>Avg answer tok</th>
          </tr>
        </thead>
        <tbody>
          {data.summary.map((s) => (
            <tr key={s.model} className={s.rank === 1 ? 'winner' : ''}>
              <td className="num">{s.rank === 1 ? '🏆' : s.rank}</td>
              <td><b>{s.model}</b><div className="muted small">{s.vendor}</div></td>
              <td className="num">
                <b>{pct(s.quality)}</b>
                <Bar value={s.quality} />
              </td>
              <Score v={s.faithfulness} />
              <Score v={s.relevance} />
              <Score v={s.keyword_recall} />
              <Score v={s.refusal_acc} />
              <Score v={s.retrieval_hit} />
              <td className="num">
                {secs(s.avg_latency_ms)}
                <Bar value={s.avg_latency_ms} max={maxLatency} kind="cost" />
              </td>
              <td className="num">{secs(s.p95_latency_ms)}</td>
              <td className="num">{s.avg_tokens_per_s}</td>
              <td className="num">{s.avg_completion_tokens}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function PerQuestion({ data }) {
  const models = data.summary.map((s) => s.model).sort()
  const [open, setOpen] = useState(null)
  const byQ = {}
  for (const r of data.per_question) {
    byQ[r.question_id] ??= { id: r.question_id, question: r.question, kind: r.kind, rows: {} }
    byQ[r.question_id].rows[r.model] = r
  }
  return (
    <div className="table-wrap">
      <table className="compare per-q">
        <thead>
          <tr>
            <th>Question</th>
            {models.map((m) => <th key={m} colSpan={2}>{m}</th>)}
          </tr>
          <tr className="subhead">
            <th />
            {models.map((m) => (
              <Fragment key={m}><th>faith / rel</th><th>latency</th></Fragment>
            ))}
          </tr>
        </thead>
        <tbody>
          {Object.values(byQ).map((q) => (
            <Fragment key={q.id}>
              <tr className="clickable" onClick={() => setOpen(open === q.id ? null : q.id)}>
                <td>
                  <span className="qid">{q.id}</span> {q.question}
                  {q.kind === 'out_of_scope' && <span className="badge">must refuse</span>}
                </td>
                {models.map((m) => {
                  const r = q.rows[m]
                  if (!r) return <Fragment key={m}><td /><td /></Fragment>
                  return (
                    <Fragment key={m}>
                      {q.kind === 'out_of_scope'
                        ? <td className={`num score ${r.correct_refusal ? 'ok' : 'bad'}`}>
                            {r.correct_refusal ? 'refused ✓' : 'answered ✗'}
                          </td>
                        : <td className="num">
                            <span className={`score ${cls(r.faithfulness)}`}>{pct(r.faithfulness)}</span>
                            {' / '}
                            <span className={`score ${cls(r.relevance)}`}>{pct(r.relevance)}</span>
                          </td>}
                      <td className="num muted">{secs(r.latency_ms)}</td>
                    </Fragment>
                  )
                })}
              </tr>
              {open === q.id && (
                <tr className="detail">
                  <td colSpan={1 + models.length * 2}>
                    <div className="answers">
                      {models.map((m) => q.rows[m] && (
                        <div className="card" key={m}>
                          <div className="card-model">{m}</div>
                          <p className="answer-text">{q.rows[m].answer}</p>
                          {q.rows[m].judge_reason && <p className="judge">Judge: {q.rows[m].judge_reason}</p>}
                        </div>
                      ))}
                    </div>
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const cls = (v) => (v == null ? 'muted' : v >= 0.8 ? 'ok' : v >= 0.5 ? 'mid' : 'bad')

function LiveStats({ stats }) {
  if (!stats?.per_model?.length) {
    return <p className="muted">No chat requests logged yet. Ask something on the Chat page.</p>
  }
  return (
    <div className="table-wrap">
      <table className="compare">
        <thead>
          <tr>
            <th>Model</th><th>Requests</th><th>Errors</th><th>Avg latency</th><th>p50</th><th>p95</th>
            <th>Warm avg</th><th>Avg prompt tok</th><th>Avg answer tok</th><th>Tok/s</th><th>Refusal rate</th>
          </tr>
        </thead>
        <tbody>
          {stats.per_model.map((m) => (
            <tr key={m.model}>
              <td><b>{m.model}</b></td>
              <td className="num">{m.requests}</td>
              <td className="num">{m.errors}</td>
              <td className="num">{secs(m.avg_latency_ms)}</td>
              <td className="num">{secs(m.p50_latency_ms)}</td>
              <td className="num">{secs(m.p95_latency_ms)}</td>
              <td className="num" title="excluding model load">{secs(m.avg_warm_latency_ms)}</td>
              <td className="num">{m.avg_prompt_tokens}</td>
              <td className="num">{m.avg_completion_tokens}</td>
              <td className="num">{m.avg_tokens_per_s}</td>
              <td className="num">{pct(m.refusal_rate)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function Compare() {
  const [data, setData] = useState(null)
  const [stats, setStats] = useState(null)
  const [error, setError] = useState('')

  const load = () => {
    api.evalLatest().then(setData).catch((e) => setError(e.message))
    api.stats('api').then(setStats).catch(() => {})
  }
  useEffect(load, [])

  const w = data?.weights
  return (
    <main className="compare-page">
      <div className="page-head">
        <div>
          <h1>Model comparison</h1>
          {data && (
            <p className="muted">
              Run <code>{data.run_id}</code> · judge <code>{data.judge_model}</code> ·{' '}
              {data.per_question.filter((r) => r.model === data.summary[0].model).length} questions per model ·
              same retrieved chunks and prompt for every model
            </p>
          )}
        </div>
        <button className="secondary" onClick={load}>Refresh</button>
      </div>

      {error && <div className="banner error">{error}</div>}

      {data && (
        <>
          <SummaryTable data={data} />
          <p className="muted small">
            Quality = {w.faithfulness}·faithfulness + {w.relevance}·relevance + {w.keyword_recall}·keyword recall.
            Faithfulness: share of the answer's claims the judge could back with a quote from the context.
            Relevance: share of the reference answer's key facts stated correctly.
            Latency excludes model load.
          </p>

          <h2>Per question <span className="muted small">(click a row to see each model's answer and the judge's reasoning)</span></h2>
          <PerQuestion data={data} />
        </>
      )}

      <h2>Live usage <span className="muted small">(from query_logs, chat requests only)</span></h2>
      <LiveStats stats={stats} />
    </main>
  )
}
