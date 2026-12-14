"""Postgres connection + schema. Safe to call init_schema() any number of times."""
import psycopg
from pgvector.psycopg import register_vector

from config import DATABASE_URL, EMBED_DIM

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,          -- sha256 of (source, section, text): stable across re-runs
    source       TEXT NOT NULL,             -- PDF file name
    chunk_index  INT  NOT NULL,             -- order within the document
    pdf_page     INT  NOT NULL,             -- 1-based page in the PDF file
    printed_page TEXT,                      -- page number printed on the page, if found
    section      TEXT,                      -- nearest heading above the chunk
    content      TEXT NOT NULL,
    token_count  INT  NOT NULL,
    embedding    vector({EMBED_DIM}) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- LLMOps: one row per /chat request (and per evaluate.py generation, source = 'eval')
CREATE TABLE IF NOT EXISTS query_logs (
    id                BIGSERIAL PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    source            TEXT NOT NULL DEFAULT 'api',   -- 'api' | 'eval'
    run_id            TEXT,                          -- evaluate.py run, NULL for live traffic
    question          TEXT NOT NULL,
    model             TEXT NOT NULL,
    top_k             INT,
    chunk_ids         TEXT[],
    chunk_scores      REAL[],
    answer            TEXT,
    refused           BOOLEAN,
    latency_ms        INT,                           -- retrieval + generation (incl. model load)
    retrieval_ms      INT,
    load_ms           INT,                           -- model swap-in time, part of latency_ms
    prompt_tokens     INT,
    completion_tokens INT,
    tokens_per_s      REAL,
    error             TEXT                           -- set when the request failed
);
CREATE INDEX IF NOT EXISTS query_logs_model_time ON query_logs (model, created_at);

-- LLMOps: per-question scores from every evaluate.py run (history = regression tracking)
CREATE TABLE IF NOT EXISTS eval_results (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    model             TEXT NOT NULL,
    judge_model       TEXT NOT NULL,
    question_id       TEXT NOT NULL,
    kind              TEXT NOT NULL,                 -- 'answerable' | 'out_of_scope'
    question          TEXT NOT NULL,
    answer            TEXT,
    retrieval_hit     BOOLEAN,
    keyword_recall    REAL,
    faithfulness      REAL,                          -- judge score, normalised 0-1
    relevance         REAL,                          -- judge score, normalised 0-1
    refused           BOOLEAN,
    correct_refusal   BOOLEAN,                       -- out_of_scope only
    latency_ms        INT,                           -- excludes model load
    prompt_tokens     INT,
    completion_tokens INT,
    tokens_per_s      REAL,
    judge_reason      TEXT
);
CREATE INDEX IF NOT EXISTS eval_results_run ON eval_results (run_id);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()
