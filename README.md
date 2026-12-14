# CHRIST University Student Helpdesk (RAG + LLMOps)

A local chatbot that answers student questions **only** from the CHRIST Handbook 2026-27.
Everything runs on your machine: FastAPI, React + Vite, PostgreSQL + pgvector, and Ollama.

| Role        | Model                                                     |
|-------------|-----------------------------------------------------------|
| Embeddings  | `nomic-embed-text` (768-dim)                              |
| Generation  | `qwen2.5:3b` (Alibaba), `gemma3:4b` (Google), `granite3.1-dense:2b` (IBM): chosen per request |
| Judge       | `qwen2.5:7b` (Alibaba): used by `evaluate.py` only, not one of the compared models |

Ollama loads one generation model at a time and swaps models on request.

## Prerequisites

- macOS with [Homebrew](https://brew.sh), Docker Desktop, Python 3.11, Node 20+
- About 10 GB of free disk space for the models

## One-time setup

```bash
# 1. Ollama: use the native app (it uses the Mac GPU). Port 11434 must be free,
#    so stop any Ollama container first, e.g.  docker stop crp-ollama
brew install ollama
brew services start ollama

# 2. Download the 5 models
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
ollama pull gemma3:4b
ollama pull granite3.1-dense:2b
ollama pull qwen2.5:7b

# 3. Configuration (defaults work as-is)
cd ~/christ-helpdesk
cp .env.example .env

# 4. Python environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

## Runbook (one command per step)

| # | Step | Command |
|---|------|---------|
| 1 | Start the database (pgvector on **:5444**) | `docker compose up -d` |
| 2 | Activate the Python environment | `source .venv/bin/activate` |
| 3 | Ingest the handbook (safe to re-run) | `python backend/ingest.py` |
| 4 | Start the backend (API on **:8010**) | `uvicorn app:app --app-dir backend --port 8010` |
| 5 | Start the frontend (new terminal) → open http://localhost:5173 | `cd frontend && npm install && npm run dev` |
| 6 | Run the evaluation (~25 min; `--limit 3` for a quick check) | `python backend/evaluate.py` |

To preview chunking without touching the database or Ollama, run `python backend/ingest.py --dry-run`.

## API (Phase 2)

| Endpoint | Purpose |
|---|---|
| `GET /health` | DB and Ollama status, chunk count |
| `GET /models` | the 3 selectable models, with an `installed` flag |
| `POST /chat` | `{question, model, top_k?}` → `{answer, sources[], model, latency_ms, retrieval_ms, load_ms, prompt_tokens, completion_tokens, refused}` |

```bash
curl -s localhost:8010/chat -H 'content-type: application/json' \
  -d '{"question":"How many times can I renew a library book?","model":"mistral:7b"}'
```

Interactive API docs are at http://localhost:8010/docs.

- **Same input for every model:** all three models get the same top-k chunks and the same grounded
  system prompt (`backend/rag.py`). Only the model name changes.
- **One model in memory at a time:** when you switch models, the previous one is unloaded (`keep_alive: 0`).
  The first answer after a switch includes the model load time, reported separately as `load_ms`.
- **Grounding rules:** the model may use only the handbook context, must cite the section and page, and must
  refuse with a fixed message if the answer isn't there. `refused` is set when the reply means "couldn't find
  this in the handbook".
- **Generation settings:** temperature 0.1 and `num_ctx` 8192.

## LLMOps (Phase 3)

### Request logging: `query_logs`
Every `/chat` request is logged, including failed ones. Each row records:
- timestamp, question, model, top_k;
- retrieved chunk IDs and their similarity scores;
- the answer and whether the model refused;
- `latency_ms`, broken down into `retrieval_ms` and `load_ms`;
- prompt and completion tokens, and tokens/s;
- the error, if the request failed.

`evaluate.py` generations are logged too, with `source='eval'` and the run's `run_id`.

### Monitoring endpoints
| Endpoint | Returns |
|---|---|
| `GET /stats?source=api\|eval\|all&hours=N` | Per model: request count, errors, average/p50/p95 latency, warm latency (excluding model load), retrieval time, token averages and totals, tokens/s, refusal rate, last request. Also includes the latest evaluation summary. |
| `GET /logs?limit=20&source=api` | The most recent requests |

### Offline evaluation: `evaluate.py`
- **Questions:** the 15 graded Q&A pairs in `eval_set.json`, plus 4 off-topic questions the bot must refuse.
- **Fair comparison:** retrieval runs once per question, so all 3 models get identical context.
- **Order of work:** each model is loaded once, warmed up, and then answers every question. After that,
  one judge model scores all the answers.

| Metric | How it is measured |
|---|---|
| Retrieval hit@5 | The cited page is in the top 5 chunks, or every `must_include` fact is in the retrieved text. This is the same for all models because retrieval is shared. |
| Keyword recall | The share of `must_include` facts that appear in the answer. Deterministic and strict: a correct paraphrase can miss a keyword. |
| Faithfulness | LLM-as-judge call 1 (RAGAS-style): the judge lists each claim, quotes evidence from the context, and marks it supported or not. The score is the supported fraction, and a pure refusal counts as 1.0 (nothing invented). |
| Relevance (correctness) | LLM-as-judge call 2: the judge lists the reference answer's key facts and marks each one present, contradicted or missing in the answer. The score is the share present. |
| Refusal accuracy | The share of off-topic questions the model correctly refuses. A refusal is the "couldn't find this in the handbook" phrase with little else after it. |
| Latency | Average and p95 of retrieval plus generation, excluding model load. Also tokens/s. |
| **Quality (used for ranking)** | 0.4 × faithfulness + 0.3 × relevance + 0.3 × keyword recall |

#### How the judge was validated
The judge was checked against known-good and known-bad answers before its scores were trusted:

| Version | What happened | Fix |
|---|---|---|
| v1: single 1–5 score for each metric | Gave phi3.5's invented "renew up to two times, once per semester" answer **5/5** faithfulness | Check claim by claim, quoting evidence before each verdict |
| v2: claim-level faithfulness, 1–5 relevance, in one call | Gave llama's wrong q6 answer ("85% = grade B, 6"; the correct answer is O, 10) relevance **5/5** | Check relevance fact by fact against the reference |
| v3 (current): two separate calls | The hallucinated answer gets faithfulness 0.33, and the correct answer gets 1.0 on both metrics | – |

The current judge still has known limits:
- **Bias:** `mistral:7b` is the judge and also one of the models being compared, so it may favour its own
  answers. You can change it with `--judge` or `JUDGE_MODEL`.
- **Self-contradicting answers:** when an answer contains both the right value and a wrong conclusion, a
  7B judge can credit the right line (phi3.5 on q6).

Every per-question row stores the judge's reasoning (unsupported, contradicted and missing facts), so a
person can check any score.

**Re-scoring:** `python backend/evaluate.py --rejudge <run_id>` re-scores the answers from a stored run with
the current judge and refusal rule. Nothing is regenerated. The result is saved as a new run, so old and new
judge versions can be compared.

**Outputs:**
- `eval_results/<run_id>/per_question.csv`, `summary.csv` and `summary.md`
- `eval_results/latest.json` (read by the `/compare` page)
- `eval_results` table in Postgres, keeping the history of every run

## How ingestion works

1. **Extraction (PyMuPDF):** reads the text blocks on each page. Page footers are dropped, and the
   printed page number in each footer is kept. Printed page = PDF page − 6.
2. **Section detection:** the handbook's headings are the same size as body text, just bold and numbered.
   - Chapters look like `9. Assessment and Promotion Policy`. A `N.` line counts as a chapter only if N is
     the next chapter number, so numbered lists aren't mistaken for chapters.
   - Subsections look like `9.1.`, `b.` or `iv.`.
   - Each chunk is labelled `Chapter › Subsection`.
3. **Chunking:** chunks are about 500 tokens with about 80 tokens of overlap, and never cross a section boundary.
4. **Embedding:** uses `nomic-embed-text`. Each chunk is embedded with the `search_document:` prefix plus its
   section title, and queries use `search_query:`.
5. **Storage:** in the `chunks` table, with an HNSW cosine index.
   - Chunk IDs are content hashes, so a re-run embeds only new or changed chunks and deletes ones that no longer exist.
   - Each run is a single transaction.

Result on the 2026-27 handbook: 109 pages → 60 sections → 142 chunks (average 375 tokens).
The first run takes about 10 s; an unchanged re-run takes about 1 s and embeds nothing.

## Results (run `20261117-214023`, 15 handbook questions + 4 off-topic, judge `mistral:7b`)

| Rank | Model | Quality | Faithfulness | Relevance | Keyword recall | Refusal acc. | Avg latency | Tokens/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | phi3.5 (Microsoft) | 87% | 97% | 76% | 84% | 100% | 18.6s | 29.8 |
| 2 | mistral:7b (Mistral AI) | 84% | 94% | 75% | 82% | 100% | 32.6s | 13.2 |
| 3 | llama3.2:3b (Meta) | 81% | 96% | 64% | 77% | 100% | 8.9s | 35.8 |

- **No clear winner on quality:** the three scores are within 6 points of each other on 15 questions,
  which is about the size of the judge's own noise.
- **Latency is the real difference:** llama3.2 is about 2× faster than phi3.5 and 3.7× faster than mistral.
- **llama3.2 answers concisely but often leaves out details**, which gives it the lowest relevance.
- **phi3.5 gives the most complete answers but is the least reliable:** its answers are long (160 tokens on
  average), and on q2 it stated 85% for the mid-semester exam instead of 75%.
- **Every model refused all 4 off-topic questions.**

**Takeaway for a helpdesk:** llama3.2 is the best default for responsiveness. phi3.5 and mistral are better
when completeness matters more than speed.

### Evidence included in this folder
- `eval_results/20261117-214023-rejudge-20261117-204332/`: final scores (`summary.md`, `summary.csv`, `per_question.csv`)
- `eval_results/20261117-204332/`: the same answers scored by the earlier judge (kept to show why the judge was changed)
- `eval_results/20261117-203744/`: a 2-question smoke test
- `eval_results/*.log`: console output of the full run and the re-scoring run
- `eval_results/db_export/`: `query_logs.csv` and `eval_results.csv`, exported from Postgres

![Chat: same question to all 3 models](docs/screenshots/chat-ask-all-3.png)
![Compare page](docs/screenshots/compare-page.png)

## Frontend (Phase 4)

React + Vite in `frontend/`. Vite forwards `/api/*` to the backend on `:8010`.

- **Chat (`/`):** pick a model from the dropdown and ask a question. Each answer shows:
  - the answer, plus a refusal badge if the model said the answer isn't in the handbook;
  - latency, including the model load time if the model was just swapped in;
  - retrieval time, prompt and answer tokens, and tokens/s;
  - expandable source chunks with their section, page and similarity score.

  **Ask all 3** sends the same question to each model in turn and shows the answers side by side.
- **Compare (`/compare`):**
  - the ranked `evaluate.py` table, from `GET /eval/latest`;
  - a per-question breakdown. Click a row to see each model's answer and the judge's reasoning;
  - live usage stats from `GET /stats`.

## Demo script

1. **Chat:** ask "How many times can I renew a library book?" with Llama 3.2. Open **Sources** to show the
   answer comes from Library Services, p.15.
2. **Ask all 3** on the same question: compare the answers, latency (about 8 s vs 20 s vs 30 s) and answer length.
3. **Refusal:** ask "Who won the FIFA World Cup in 2022?". All three models refuse, which shows the bot is
   grounded in the handbook.
4. **Compare:** walk through the ranking and the quality vs latency trade-off. Open q6 (the grading scale)
   to show a wrong answer and how the judge flags the contradicted fact.
5. **Live usage:** the requests you just made appear under Live usage, read from `query_logs`.

## Project layout

```
docker-compose.yml   Postgres 16 + pgvector
.env.example         settings (DB URL, Ollama URL, chunk size)
eval_set.json        15 graded handbook Q&A pairs (used in Phase 3)
data/handbook.pdf    knowledge base
backend/
  config.py          settings loader
  db.py              connection + schema
  ingest.py          PDF -> chunks -> embeddings -> pgvector
  rag.py             retrieve -> grounded prompt -> Ollama
  app.py             FastAPI: /health, /models, /chat, /stats, /logs
  evaluate.py        3-model evaluation + LLM-as-judge -> eval_results/
frontend/
  src/pages/Chat.jsx     chat UI
  src/pages/Compare.jsx  /compare: eval table + live stats
  src/api.js             backend client
```

## Troubleshooting

- **The DB port is in use:** change `5444` in `docker-compose.yml` and in `.env`.
- **`ollama list` shows the wrong models:** you are talking to another Ollama, probably a Docker container
  on port 11434. Stop it with `docker stop <name>`.
- **Inspect the stored chunks:**
  `docker exec -it christ-helpdesk-db psql -U helpdesk -c "select pdf_page, section, token_count from chunks order by chunk_index limit 20"`
