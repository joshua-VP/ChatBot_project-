"""
FastAPI app.   Run:  uvicorn app:app --app-dir backend --port 8010

    GET  /health   DB + Ollama status
    GET  /models   the 3 selectable generation models
    POST /chat     {question, model} -> grounded answer + sources + latency + token counts
    GET  /stats    per-model aggregates from query_logs (+ latest evaluation run)
    GET  /logs     most recent logged requests
    GET  /eval/latest  latest evaluate.py comparison (for the /compare page)
"""
import json
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import rag
from config import DEFAULT_MODEL, MODELS, ROOT, TOP_K
from db import init_schema


@asynccontextmanager
async def lifespan(_app):
    init_schema(rag.db())  # make sure query_logs / eval_results exist
    yield


app = FastAPI(title="CHRIST Student Helpdesk API", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    model: str = DEFAULT_MODEL
    top_k: int = Field(default=TOP_K, ge=1, le=10)


class Source(BaseModel):
    id: str
    section: str | None
    pdf_page: int
    printed_page: str | None
    score: float
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str
    latency_ms: int
    retrieval_ms: int
    load_ms: int
    prompt_tokens: int
    completion_tokens: int
    tokens_per_s: float | None
    refused: bool


@app.get("/health")
def health():
    status = {"db": False, "ollama": False}
    try:
        status["chunks"] = rag.db().execute("SELECT count(*) FROM chunks").fetchone()[0]
        status["db"] = True
    except Exception as e:  # noqa: BLE001 - report any DB failure
        status["db_error"] = str(e)
    status["ollama"] = bool(rag.installed_models())
    return status


@app.get("/models")
def models():
    installed = rag.installed_models()
    return {
        "default": DEFAULT_MODEL,
        "models": [{"id": mid, **meta, "installed": mid in installed} for mid, meta in MODELS.items()],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"Unknown model '{req.model}'. Choose one of: {', '.join(MODELS)}")
    question = req.question.strip()
    try:
        result = rag.answer(question, req.model, req.top_k)
    except httpx.HTTPStatusError as e:
        rag.log_query(question, req.model, req.top_k, error=f"ollama {e.response.status_code}: {e.response.text[:500]}")
        raise HTTPException(502, f"Ollama error: {e.response.text}") from e
    except httpx.HTTPError as e:
        rag.log_query(question, req.model, req.top_k, error=f"unreachable: {e}")
        raise HTTPException(503, f"Cannot reach Ollama: {e}") from e
    rag.log_query(question, req.model, req.top_k, result)
    return result


@app.get("/stats")
def stats(source: Literal["api", "eval", "all"] = "all", hours: int | None = Query(None, ge=1)):
    """Per-model operational metrics from query_logs, for the dashboard."""
    where, params = ["TRUE"], []
    if source != "all":
        where.append("source = %s"); params.append(source)
    if hours:
        where.append("created_at > now() - make_interval(hours => %s)"); params.append(hours)
    rows = rag.db().execute(f"""
        SELECT model,
               count(*)                                                        AS requests,
               count(*) FILTER (WHERE error IS NOT NULL)                       AS errors,
               round(avg(latency_ms))                                          AS avg_latency_ms,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms)        AS p50_latency_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)        AS p95_latency_ms,
               round(avg(latency_ms - load_ms))                                AS avg_warm_latency_ms,
               round(avg(retrieval_ms))                                        AS avg_retrieval_ms,
               round(avg(prompt_tokens))                                       AS avg_prompt_tokens,
               round(avg(completion_tokens))                                   AS avg_completion_tokens,
               coalesce(sum(prompt_tokens + completion_tokens), 0)             AS total_tokens,
               round(avg(tokens_per_s)::numeric, 1)                            AS avg_tokens_per_s,
               round(avg(refused::int)::numeric, 3)                            AS refusal_rate,
               max(created_at)                                                 AS last_request
        FROM query_logs WHERE {" AND ".join(where)}
        GROUP BY model ORDER BY model""", params).fetchall()
    cols = ["model", "requests", "errors", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms",
            "avg_warm_latency_ms", "avg_retrieval_ms", "avg_prompt_tokens", "avg_completion_tokens",
            "total_tokens", "avg_tokens_per_s", "refusal_rate", "last_request"]
    per_model = [{c: (float(v) if isinstance(v, Decimal) else v) for c, v in zip(cols, r)} for r in rows]
    return {
        "filter": {"source": source, "hours": hours},
        "total_requests": sum(m["requests"] for m in per_model),
        "per_model": per_model,
        "latest_eval": latest_eval(),
    }


def latest_eval() -> dict | None:
    run = rag.db().execute("SELECT run_id, judge_model, max(created_at) FROM eval_results "
                           "GROUP BY run_id, judge_model ORDER BY 3 DESC LIMIT 1").fetchone()
    if not run:
        return None
    rows = rag.db().execute("""
        SELECT model,
               avg(retrieval_hit::int)   FILTER (WHERE kind = 'answerable'),
               avg(keyword_recall)       FILTER (WHERE kind = 'answerable'),
               avg(faithfulness)         FILTER (WHERE kind = 'answerable'),
               avg(relevance)            FILTER (WHERE kind = 'answerable'),
               avg(correct_refusal::int) FILTER (WHERE kind = 'out_of_scope'),
               avg(latency_ms)
        FROM eval_results WHERE run_id = %s GROUP BY model ORDER BY model""", (run[0],)).fetchall()
    cols = ["model", "retrieval_hit", "keyword_recall", "faithfulness", "relevance",
            "refusal_accuracy", "avg_latency_ms"]
    return {"run_id": run[0], "judge_model": run[1], "finished_at": run[2],
            "models": [{c: (round(float(v), 3) if isinstance(v, (float, Decimal)) else v)
                        for c, v in zip(cols, r)} for r in rows]}


@app.get("/logs")
def logs(limit: int = Query(20, ge=1, le=200), source: Literal["api", "eval", "all"] = "api"):
    """Most recent requests, newest first (for a 'recent queries' panel)."""
    cond = "" if source == "all" else "WHERE source = %s"
    rows = rag.db().execute(f"""
        SELECT id, created_at, source, model, question, refused, latency_ms, prompt_tokens,
               completion_tokens, error, chunk_ids
        FROM query_logs {cond} ORDER BY id DESC LIMIT %s""",
        ([source] if cond else []) + [limit]).fetchall()
    cols = ["id", "created_at", "source", "model", "question", "refused", "latency_ms",
            "prompt_tokens", "completion_tokens", "error", "chunk_ids"]
    return [dict(zip(cols, r)) for r in rows]


@app.get("/eval/latest")
def eval_latest():
    """The comparison written by evaluate.py (eval_results/latest.json)."""
    path = ROOT / "eval_results" / "latest.json"
    if not path.exists():
        raise HTTPException(404, "No evaluation yet. Run: python backend/evaluate.py")
    return json.loads(path.read_text())
