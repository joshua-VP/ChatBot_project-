"""
Retrieval-augmented generation over the handbook.

    retrieve()      question -> top-k chunks (pgvector cosine search)
    build_messages() chunks + question -> grounded chat prompt (identical for every model)
    generate()      prompt -> answer from the chosen Ollama model
    answer()        all three, timed

Only the model name changes between llama3.2 / phi3.5 / mistral; the retrieved chunks and
the prompt are byte-for-byte the same, so the comparison between models is fair.
"""
import re
import time

import httpx
import numpy as np

from config import EMBED_MODEL, OLLAMA_URL, QUERY_PREFIX, TOP_K
from db import connect

SYSTEM_PROMPT = """You are the CHRIST University Student Helpdesk assistant.
You answer questions using ONLY the handbook excerpts provided in the CONTEXT section.

Rules:
1. Use only facts stated in the CONTEXT. Do not use outside knowledge and do not guess.
2. Cite where each fact comes from, using the source's section and page, e.g. (Assessment and Promotion Policy, p.50).
3. If the CONTEXT does not contain the answer, reply exactly:
   "I couldn't find this in the CHRIST Handbook 2026-27. Please contact your department office or the Student Services desk."
   Do not add anything else in that case.
4. Be concise: a direct answer first, then supporting details as short bullet points if needed.
5. Quote numbers (percentages, fees, dates, limits) exactly as written in the CONTEXT."""

# Models paraphrase the refusal sentence, so match its meaning rather than exact text.
REFUSAL_RE = re.compile(r"(couldn't|could not|cannot|can't|unable to) (find|locate)[^.]*handbook", re.I)

GEN_OPTIONS = {
    "temperature": 0.1,  # near-deterministic: we want faithful answers, not creative ones
    "num_ctx": 8192,     # 5 chunks x ~500 tokens + prompt fits comfortably
}

_http = httpx.Client(timeout=300)
_conn = None
_loaded_model: str | None = None


def db():
    global _conn
    if _conn is None or _conn.closed:
        _conn = connect()
        _conn.autocommit = True  # each log insert commits on its own
    return _conn


# ---------------------------------------------------------------- retrieval
def embed_query(question: str) -> np.ndarray:
    r = _http.post(f"{OLLAMA_URL}/api/embed",
                   json={"model": EMBED_MODEL, "input": QUERY_PREFIX + question,
                         "keep_alive": "60m"})  # small; keep resident across LLM swaps
    r.raise_for_status()
    return np.array(r.json()["embeddings"][0])


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    vec = embed_query(question)
    rows = db().execute(
        """SELECT id, section, pdf_page, printed_page, content, 1 - (embedding <=> %s) AS score
           FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
        (vec, vec, k)).fetchall()
    return [
        {"id": r[0], "section": r[1], "pdf_page": r[2], "printed_page": r[3],
         "content": r[4], "score": round(float(r[5]), 4)}
        for r in rows
    ]


# ---------------------------------------------------------------- prompt
def page_label(c: dict) -> str:
    return f"p.{c['printed_page']}" if c["printed_page"] else f"PDF page {c['pdf_page']}"


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[Source {i}] Section: {c['section']} | Page: {page_label(c)}\n{c['content']}"
        for i, c in enumerate(chunks, 1)
    )
    user = f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer using only the CONTEXT above."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def is_refusal(text: str) -> bool:
    """Refusal phrase present AND little else. Models sometimes open with the phrase and then answer
    anyway ("I couldn't find ... that X guarantees Y. Submitting does not guarantee ..."): not a refusal."""
    m = REFUSAL_RE.search(text)
    if not m or m.start() > 60:  # a real refusal opens with the phrase; quoting it at the end isn't one
        return False
    first_sentence_end = text.find(".", m.end())
    rest = text[first_sentence_end + 1:] if first_sentence_end != -1 else ""
    rest = re.sub(r"Please (contact|refer)[^.]*\.?", "", rest)
    return len(rest.split()) < 25


# ---------------------------------------------------------------- generation
def unload(model: str) -> None:
    """Free the model's memory (keep_alive=0) so only one LLM is resident at a time."""
    try:
        _http.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    except httpx.HTTPError:
        pass


def generate(model: str, messages: list[dict]) -> dict:
    global _loaded_model
    if _loaded_model and _loaded_model != model:
        unload(_loaded_model)
    _loaded_model = model

    r = _http.post(f"{OLLAMA_URL}/api/chat", json={
        "model": model, "messages": messages, "stream": False, "options": GEN_OPTIONS,
    })
    r.raise_for_status()
    data = r.json()
    eval_s = data.get("eval_duration", 0) / 1e9
    return {
        "answer": data["message"]["content"].strip(),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
        "load_ms": round(data.get("load_duration", 0) / 1e6),  # >0 when the model was swapped in
        "tokens_per_s": round(data.get("eval_count", 0) / eval_s, 1) if eval_s else None,
    }


def answer(question: str, model: str, k: int = TOP_K, chunks: list[dict] | None = None) -> dict:
    """Pass `chunks` to reuse a retrieval (evaluate.py does, so all models see identical context)."""
    t0 = time.perf_counter()
    if chunks is None:
        chunks = retrieve(question, k)
    t1 = time.perf_counter()
    out = generate(model, build_messages(question, chunks))
    t2 = time.perf_counter()
    return {
        **out,
        "model": model,
        "sources": chunks,
        "refused": is_refusal(out["answer"]),
        "retrieval_ms": round((t1 - t0) * 1000),
        "latency_ms": round((t2 - t0) * 1000),
    }


def installed_models() -> set[str]:
    try:
        tags = _http.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]
    except (httpx.HTTPError, KeyError):
        return set()
    names = {m["name"] for m in tags}
    return names | {n.removesuffix(":latest") for n in names}


# ---------------------------------------------------------------- LLMOps logging
def log_query(question: str, model: str, top_k: int, result: dict | None = None,
              error: str | None = None, source: str = "api", run_id: str | None = None) -> None:
    """Write one row to query_logs. Never raises: logging must not break a user's answer."""
    r = result or {}
    sources = r.get("sources", [])
    try:
        db().execute(
            """INSERT INTO query_logs (source, run_id, question, model, top_k, chunk_ids, chunk_scores,
                   answer, refused, latency_ms, retrieval_ms, load_ms, prompt_tokens,
                   completion_tokens, tokens_per_s, error)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (source, run_id, question, model, top_k,
             [c["id"] for c in sources], [c["score"] for c in sources],
             r.get("answer"), r.get("refused"), r.get("latency_ms"), r.get("retrieval_ms"),
             r.get("load_ms"), r.get("prompt_tokens"), r.get("completion_tokens"),
             r.get("tokens_per_s"), error))
    except Exception as e:  # noqa: BLE001
        print(f"[log_query] failed to log: {e}")
