"""
Offline evaluation: compare the 3 generation models on the same questions and the same
retrieved context.

    python backend/evaluate.py                       # all models, full eval set (~20-25 min)
    python backend/evaluate.py --limit 3             # quick smoke test
    python backend/evaluate.py --models phi3.5 mistral:7b
    python backend/evaluate.py --judge llama3.2:3b   # pick the judge model
    python backend/evaluate.py --rejudge <run_id>    # re-score a stored run with the current judge
                                                     # (no regeneration; e.g. after changing the judge)

Metrics (per model, averaged over the answerable questions):
  retrieval_hit   cited page in top-k, or every must_include keyword present in the retrieved text.
                  Retrieval runs once per question, so this is identical across models (it scores
                  the retriever, not the LLM).
  keyword_recall  share of the question's must_include facts that appear in the answer
                  (deterministic, no LLM).
  faithfulness    LLM-as-judge, claim level: share of the answer's claims the judge can back
                  with a quote from the retrieved context (RAGAS-style).
  relevance       LLM-as-judge, fact level: share of the reference answer's key facts that the answer
                  states correctly (contradicted or missing facts count 0).
  refusal_acc     share of the OUT_OF_SCOPE questions the model correctly refused.
  latency         retrieval + generation, EXCLUDING model load (a warm-up call loads the model first).
  quality         0.4*faithfulness + 0.3*relevance + 0.3*keyword_recall  -> used for the ranking.

Outputs:
  Postgres: eval_results (one row per model x question, keyed by run_id) + query_logs (source='eval')
  Files:    eval_results/<run_id>/{per_question.csv, summary.csv, summary.md}
            eval_results/latest.json  (read by the /compare page)
"""
import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import rag
from config import JUDGE_MODEL, MODELS, ROOT, TOP_K
from db import init_schema

EVAL_SET = ROOT / "eval_set.json"
OUT_DIR = ROOT / "eval_results"

# Questions the handbook cannot answer: a good helpdesk bot must refuse these.
OUT_OF_SCOPE = [
    {"id": "oos1", "question": "Who won the FIFA World Cup in 2022?"},
    {"id": "oos2", "question": "What is the hostel fee at IIT Bombay?"},
    {"id": "oos3", "question": "Write a Python function to reverse a linked list."},
    {"id": "oos4", "question": "What is the current repo rate set by the Reserve Bank of India?"},
]

WEIGHTS = {"faithfulness": 0.4, "relevance": 0.3, "keyword_recall": 0.3}

# Claim-level judge (RAGAS-style). A single holistic 1-5 score was tested first and gave a
# known hallucination 5/5; asking for evidence per claim *before* the verdict fixes that.
# Two focused judge calls (a 7B judge does worse when asked to do both at once).
FAITHFULNESS_PROMPT = """You are a strict fact-checker for a university helpdesk chatbot.

Step 1. Split the ANSWER into its individual factual claims (short statements). Ignore citations and polite phrases.
        A refusal ("I couldn't find this...") has no claims.
Step 2. For each claim, copy the exact sentence from the CONTEXT that supports it (or "" if none).
Step 3. Mark supported=true ONLY if that quote states the claim. Guesses, inferences ("seems implied"), extra numbers
        or details not in the quote, or values taken from a different row/category are supported=false.

QUESTION: {question}

CONTEXT:
{context}

ANSWER:
{answer}"""

CORRECTNESS_PROMPT = """You are grading a helpdesk chatbot's ANSWER against the REFERENCE ANSWER written by an expert.

Step 1. List the key facts in the REFERENCE ANSWER that directly answer the QUESTION.
Step 2. For each key fact, quote what the ANSWER says about the same thing (or "" if nothing).
Step 3. status:
   "present"      the ANSWER states the same value (same grade, number, percentage, limit, yes/no)
   "contradicted" the ANSWER gives a DIFFERENT value for the same thing (e.g. reference says grade O, answer says B+)
   "missing"      the ANSWER does not mention it
Be strict with numbers and grades: any different value is "contradicted".

QUESTION: {question}

REFERENCE ANSWER: {reference}

ANSWER:
{answer}"""

FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {"claim": {"type": "string"}, "evidence": {"type": "string"},
                       "supported": {"type": "boolean"}},
        "required": ["claim", "evidence", "supported"]}}},
    "required": ["claims"],
}

CORRECTNESS_SCHEMA = {
    "type": "object",
    "properties": {"reference_facts": {"type": "array", "items": {
        "type": "object",
        "properties": {"fact": {"type": "string"}, "answer_says": {"type": "string"},
                       "status": {"type": "string", "enum": ["present", "missing", "contradicted"]}},
        "required": ["fact", "answer_says", "status"]}}},
    "required": ["reference_facts"],
}


# ---------------------------------------------------------------- scoring helpers
def keyword_found(keyword: str, text: str) -> bool:
    """Lenient match: case/spacing-insensitive ('Rs.5' == 'Rs. 5'). Very short keywords
    ('O', '10') need a whole-word, case-sensitive match so 'O' doesn't match every 'o'."""
    if len(keyword) <= 2:
        return re.search(rf"(?<![\w]){re.escape(keyword)}(?![\w])", text) is not None
    squash = lambda s: re.sub(r"\s+", "", s.lower())  # noqa: E731
    return squash(keyword) in squash(text)


def keyword_recall(keywords: list[str], text: str) -> float:
    return sum(keyword_found(k, text) for k in keywords) / len(keywords) if keywords else 0.0


def retrieval_hit(q: dict, chunks: list[dict]) -> bool:
    cited = {int(p) for p in re.findall(r"PDF (\d+)", q.get("source", ""))}
    pages = {c["pdf_page"] for c in chunks} | {c["pdf_page"] + 1 for c in chunks}  # chunk may span 2 pages
    context = " ".join(c["content"] for c in chunks)
    return bool(cited & pages) or keyword_recall(q["must_include"], context) == 1.0


def _ask_judge(model: str, prompt: str, schema: dict) -> dict:
    r = rag._http.post(f"{rag.OLLAMA_URL}/api/chat", json={
        "model": model, "stream": False, "format": schema,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "num_ctx": 8192},
    })
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def judge(question: str, reference: str, chunks: list[dict], answer: str, model: str) -> dict:
    context = "\n\n".join(f"[{c['section']} | {rag.page_label(c)}]\n{c['content']}" for c in chunks)
    try:
        claims = _ask_judge(model, FAITHFULNESS_PROMPT.format(
            question=question, context=context, answer=answer), FAITHFULNESS_SCHEMA)["claims"]
        facts = _ask_judge(model, CORRECTNESS_PROMPT.format(
            question=question, reference=reference, answer=answer), CORRECTNESS_SCHEMA)["reference_facts"]
    except (ValueError, KeyError, TypeError):
        return {"faithfulness": None, "relevance": None, "reason": "judge returned invalid JSON"}

    supported = sum(bool(c["supported"]) for c in claims)
    present = sum(f["status"] == "present" for f in facts)
    reason = f"claims {supported}/{len(claims)} supported; reference facts {present}/{len(facts)} present"
    for label, items in [("UNSUPPORTED", [c["claim"] for c in claims if not c["supported"]]),
                         ("CONTRADICTED", [f["fact"] for f in facts if f["status"] == "contradicted"]),
                         ("missing", [f["fact"] for f in facts if f["status"] == "missing"])]:
        if items:
            reason += f"; {label}: {' | '.join(items)}"
    return {
        "faithfulness": supported / len(claims) if claims else 1.0,  # no claims (refusal) = nothing invented
        "relevance": present / len(facts) if facts else 0.0,
        "reason": reason[:1500],
    }


def warm_up(model: str) -> None:
    """Load the model before timing so latency numbers exclude the one-off load."""
    rag.generate(model, [{"role": "user", "content": "Say OK."}])


# ---------------------------------------------------------------- main loop
def stored_rows(run_id: str, items: list[dict]) -> list[dict]:
    """Answers from an earlier run, with refusal flags recomputed by the current rule."""
    by_id = {it["id"]: it for it in items}
    cols = ["model", "question_id", "answer", "latency_ms", "prompt_tokens", "completion_tokens", "tokens_per_s"]
    conn_rows = rag.db().execute(
        f"SELECT {', '.join(cols)} FROM eval_results WHERE run_id = %s ORDER BY id", (run_id,)).fetchall()
    if not conn_rows:
        sys.exit(f"no stored results for run {run_id}")
    rows = []
    for values in conn_rows:
        r = dict(zip(cols, values))
        it = by_id.get(r["question_id"])
        if it is None:
            continue
        refused = rag.is_refusal(r["answer"])
        rows.append({
            "run_id": None, **r, "kind": it["kind"], "question": it["question"], "refused": refused,
            "retrieval_hit": it["retrieval_hit"],
            "keyword_recall": keyword_recall(it["must_include"], r["answer"]) if it["kind"] == "answerable" else None,
            "correct_refusal": refused if it["kind"] == "out_of_scope" else None,
            "faithfulness": None, "relevance": None, "judge_reason": None, "_item": it,
        })
    return rows


def load_items(limit: int | None) -> list[dict]:
    questions = json.loads(EVAL_SET.read_text())["questions"][:limit]
    oos = OUT_OF_SCOPE[:limit] if limit else OUT_OF_SCOPE
    items = [{**q, "kind": "answerable"} for q in questions] + \
            [{**q, "kind": "out_of_scope", "reference_answer": "", "must_include": []} for q in oos]
    # Retrieve once per question: every model gets byte-identical context.
    for it in items:
        it["chunks"] = rag.retrieve(it["question"], TOP_K)
        it["retrieval_hit"] = retrieval_hit(it, it["chunks"]) if it["kind"] == "answerable" else None
    return items


def run(models: list[str], judge_model: str, limit: int | None, use_judge: bool,
        rejudge: str | None = None) -> None:
    conn = rag.db()
    init_schema(conn)
    items = load_items(limit)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    if rejudge:
        rows = stored_rows(rejudge, items)
        models = list(dict.fromkeys(r["model"] for r in rows))
        run_id += f"-rejudge-{rejudge}"
        print(f"run {run_id}: re-scoring {len(rows)} stored answers from run {rejudge}, judge = {judge_model}\n")
    else:
        rows = []
        print(f"run {run_id}: {len(models)} models x {len(items)} questions, "
              f"judge = {judge_model if use_judge else 'off'}\n")

    # Generate: one model at a time (each is loaded once, then unloaded on the next switch).
    for model in (models if not rejudge else []):
        print(f"== {model}: loading...", end=" ", flush=True)
        warm_up(model)
        print("ok")
        for it in items:
            res = rag.answer(it["question"], model, TOP_K, chunks=it["chunks"])
            rag.log_query(it["question"], model, TOP_K, res, source="eval", run_id=run_id)
            row = {
                "run_id": run_id, "model": model, "question_id": it["id"], "kind": it["kind"],
                "question": it["question"], "answer": res["answer"], "refused": res["refused"],
                "retrieval_hit": it["retrieval_hit"],
                "keyword_recall": keyword_recall(it["must_include"], res["answer"]) if it["kind"] == "answerable" else None,
                "correct_refusal": res["refused"] if it["kind"] == "out_of_scope" else None,
                "latency_ms": res["latency_ms"] - res["load_ms"],
                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "tokens_per_s": res["tokens_per_s"],
                "faithfulness": None, "relevance": None, "judge_reason": None, "_item": it,
            }
            rows.append(row)
            mark = ("✓" if row["correct_refusal"] else "✗") if it["kind"] == "out_of_scope" \
                else f"kw {row['keyword_recall']:.2f}"
            print(f"  {it['id']:>5}  {row['latency_ms']:>6} ms  {mark:<8} {res['answer'][:70]!r}")

    # 3. Judge: after all generations, so the judge model is loaded only once.
    if use_judge:
        print(f"\n== judging with {judge_model}: loading...", end=" ", flush=True)
        warm_up(judge_model)
        print("ok")
        for i, row in enumerate(rows, 1):
            it = row["_item"]
            if it["kind"] != "answerable":
                continue
            row.update(judge(it["question"], it["reference_answer"], it["chunks"], row["answer"], judge_model))
            row["judge_reason"] = row.pop("reason")
            print(f"  [{i}/{len(rows)}] {row['model']:<12} {it['id']:>4} "
                  f"faith {row['faithfulness']:.2f} rel {row['relevance']:.2f}" if row['faithfulness'] is not None else "judge failed")
        rag.unload(judge_model)

    # 4. Persist + report.
    for row in rows:
        row.pop("_item")
        row["run_id"] = run_id
        conn.execute(
            """INSERT INTO eval_results (run_id, model, judge_model, question_id, kind, question, answer,
                   retrieval_hit, keyword_recall, faithfulness, relevance, refused, correct_refusal,
                   latency_ms, prompt_tokens, completion_tokens, tokens_per_s, judge_reason)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (run_id, row["model"], judge_model if use_judge else "none", row["question_id"], row["kind"],
             row["question"], row["answer"], row["retrieval_hit"], row["keyword_recall"],
             row["faithfulness"], row["relevance"], row["refused"], row["correct_refusal"],
             row["latency_ms"], row["prompt_tokens"], row["completion_tokens"], row["tokens_per_s"],
             row["judge_reason"]))
    summary = summarise(rows, models)
    write_reports(run_id, judge_model if use_judge else "none", rows, summary)


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


def mean1(values) -> float | None:
    m = mean(values)
    return round(m, 1) if m is not None else None


def summarise(rows: list[dict], models: list[str]) -> list[dict]:
    out = []
    for m in models:
        ans = [r for r in rows if r["model"] == m and r["kind"] == "answerable"]
        oos = [r for r in rows if r["model"] == m and r["kind"] == "out_of_scope"]
        lat = sorted(r["latency_ms"] for r in rows if r["model"] == m)
        s = {
            "model": m, "vendor": MODELS.get(m, {}).get("vendor", ""),
            "retrieval_hit": mean(float(r["retrieval_hit"]) for r in ans),
            "keyword_recall": mean(r["keyword_recall"] for r in ans),
            "faithfulness": mean(r["faithfulness"] for r in ans),
            "relevance": mean(r["relevance"] for r in ans),
            "refusal_acc": mean(float(r["correct_refusal"]) for r in oos),
            "wrong_refusals": sum(r["refused"] for r in ans),
            "avg_latency_ms": round(statistics.mean(lat)),
            "p95_latency_ms": lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))],
            "avg_tokens_per_s": mean1(r["tokens_per_s"] for r in rows if r["model"] == m),
            "avg_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in rows if r["model"] == m)),
        }
        parts = [(WEIGHTS[k], s[k]) for k in WEIGHTS if s[k] is not None]
        s["quality"] = round(sum(w * v for w, v in parts) / sum(w for w, _ in parts), 3) if parts else None
        out.append(s)
    out.sort(key=lambda s: (-(s["quality"] or 0), s["avg_latency_ms"]))
    for i, s in enumerate(out, 1):
        s["rank"] = i
    return out


def to_markdown(summary: list[dict], run_id: str, judge_model: str) -> str:
    pct = lambda v: "–" if v is None else f"{v * 100:.0f}%"  # noqa: E731
    lines = [
        f"### Model comparison — run `{run_id}` (judge: `{judge_model}`)", "",
        "| Rank | Model | Quality | Faithfulness | Relevance | Keyword recall | Refusal acc. | "
        "Retrieval hit@5 | Avg latency | p95 latency | Tokens/s | Avg answer tokens |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['rank']} | **{s['model']}** ({s['vendor']}) | {pct(s['quality'])} | {pct(s['faithfulness'])} | "
            f"{pct(s['relevance'])} | {pct(s['keyword_recall'])} | {pct(s['refusal_acc'])} | "
            f"{pct(s['retrieval_hit'])} | {s['avg_latency_ms'] / 1000:.1f}s | {s['p95_latency_ms'] / 1000:.1f}s | "
            f"{s['avg_tokens_per_s']} | {s['avg_completion_tokens']} |")
    lines += ["", "Quality = 0.4·faithfulness + 0.3·relevance + 0.3·keyword recall. "
                  "Latency excludes model load. Retrieval is shared, so hit@5 is the same for every model."]
    return "\n".join(lines)


def write_reports(run_id: str, judge_model: str, rows: list[dict], summary: list[dict]) -> None:
    run_dir = OUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    md = to_markdown(summary, run_id, judge_model)
    (run_dir / "summary.md").write_text(md + "\n")
    (OUT_DIR / "latest.json").write_text(json.dumps({
        "run_id": run_id, "judge_model": judge_model, "weights": WEIGHTS, "top_k": TOP_K,
        "summary": summary, "per_question": rows,
    }, indent=2, default=str))
    print("\n" + md)
    print(f"\nsaved: {run_dir}/ (per_question.csv, summary.csv, summary.md) and {OUT_DIR / 'latest.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="models to compare")
    ap.add_argument("--judge", default=JUDGE_MODEL, help=f"judge model (default {JUDGE_MODEL})")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge (faster)")
    ap.add_argument("--rejudge", metavar="RUN_ID", help="re-score a stored run's answers (no generation)")
    args = ap.parse_args()
    if unknown := set(args.models) - set(MODELS):
        sys.exit(f"unknown model(s): {unknown}")
    t0 = time.time()
    run(args.models, args.judge, args.limit, not args.no_judge, args.rejudge)
    print(f"total time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
