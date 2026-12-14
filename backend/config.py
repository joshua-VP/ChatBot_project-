"""Central settings, read from the project-root .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://helpdesk:helpdesk@localhost:5444/helpdesk")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM = 768  # nomic-embed-text output size
PDF_PATH = ROOT / os.getenv("PDF_PATH", "data/handbook.pdf")
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

TOP_K = int(os.getenv("TOP_K", "5"))
API_PORT = int(os.getenv("API_PORT", "8010"))

# The three generation models users can pick from. Adding one here is the only change needed.
MODELS = {
    "qwen2.5:3b": {"label": "Qwen 2.5 3B", "vendor": "Alibaba"},
    "gemma3:4b": {"label": "Gemma 3 4B", "vendor": "Google"},
    "granite3.1-dense:2b": {"label": "Granite 3.1 2B", "vendor": "IBM"},
}
DEFAULT_MODEL = "qwen2.5:3b"

# LLM-as-judge for evaluate.py. Qwen 2.5 7B is deliberately NOT one of the compared models,
# so the judge has no reason to favour its own answers.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")

# nomic-embed-text was trained with task prefixes; using them improves retrieval.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
