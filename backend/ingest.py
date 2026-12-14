"""
Ingest the handbook PDF into pgvector.

    python backend/ingest.py            # extract -> chunk -> embed -> upsert
    python backend/ingest.py --dry-run  # extract + chunk only, print a sample, no DB/Ollama

Pipeline
  1. Extract text blocks page by page (PyMuPDF). Page footers are dropped, but the
     printed page number they contain is kept as metadata.
  2. Detect section headings. In this handbook headings are NOT larger text; they are
     bold lines with numbering: "9. Assessment and Promotion Policy" (chapter) and
     "9.1. Grading Scheme" / "b. Attendance eligibility" / "iv. Attendance Regulations"
     (subsections). A "N." line only counts as a chapter if N is the next chapter
     number, so numbered lists ("1. Download the form ...") are not mistaken for one.
  3. Chunk inside each section (~CHUNK_TOKENS tokens, CHUNK_OVERLAP overlap). Chunks
     never cross a section boundary.
  4. Embed with nomic-embed-text ("search_document: " prefix + section title + text).
  5. Upsert into `chunks`. Chunk ids are content hashes, so re-runs only embed new or
     changed chunks and delete chunks that no longer exist. Everything runs in a
     single transaction.
"""
import argparse
import hashlib
import re
import sys
import time
from dataclasses import dataclass

import httpx
import pymupdf
import tiktoken

from config import (CHUNK_OVERLAP, CHUNK_TOKENS, DOC_PREFIX, EMBED_MODEL,
                    OLLAMA_URL, PDF_PATH)

FOOTER_Y = 550        # blocks starting below this y-coordinate are page footers
MIN_CHUNK_TOKENS = 15  # drop fragments shorter than this
EMBED_BATCH = 32

# tiktoken is used only to *measure* chunk size. It approximates nomic's own
# tokenizer closely enough for ~500-token chunks (nomic accepts up to 2048 in Ollama).
ENC = tiktoken.get_encoding("cl100k_base")

CHAPTER_RE = re.compile(r"^(\d{1,2})\.\s+(\S.*)")
SUBSECTION_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})+\.?|[a-z]\.|[ivx]{1,4}\.)\s+(\S.*)")


@dataclass
class Block:
    text: str
    pdf_page: int
    printed_page: str | None
    first_line: str = ""
    heading: tuple[str, str] | None = None  # ("chapter" | "sub", title)


@dataclass
class Chunk:
    section: str
    text: str
    pdf_page: int
    printed_page: str | None
    tokens: int


def n_tokens(text: str) -> int:
    return len(ENC.encode(text))


def clean(text: str) -> str:
    text = " ".join(text.split())
    return text.replace(" • ", "\n• ")


def short_title(text: str) -> str:
    """'i. General Code of Conduct - The following ...' -> 'i. General Code of Conduct'"""
    title = re.split(r"\s[-–—]\s|:\s|\s\(\*", text, maxsplit=1)[0]
    return title[:90].rstrip(" .,")


# ---------------------------------------------------------------- 1. extract
def extract_blocks(doc: pymupdf.Document) -> list[Block]:
    blocks: list[Block] = []
    for page in doc:
        body, printed_page = [], None
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b["type"] != 0:  # images
                continue
            lines = [l for l in b["lines"] if "".join(s["text"] for s in l["spans"]).strip()]
            if not lines:
                continue
            if b["bbox"][1] >= FOOTER_Y:
                footer = " ".join(s["text"] for l in lines for s in l["spans"])
                m = re.search(r"\b(\d{1,3})\b", footer.replace("2026-27", ""))
                printed_page = m.group(1) if m else printed_page
                continue
            body.append(lines)

        for lines in body:
            text = clean(" ".join(s["text"] for l in lines for s in l["spans"]))
            if text.count(".") > 0.3 * len(text):  # blank form fields "Name: ......"
                continue
            first_span = lines[0]["spans"][0]
            is_bold = "Bold" in first_span["font"] or bool(first_span["flags"] & 16)
            first = clean("".join(s["text"] for s in lines[0]["spans"]))
            blocks.append(Block(text, page.number + 1, None, first,
                                ("bold", "") if is_bold else None))
        for blk in blocks:
            if blk.pdf_page == page.number + 1:
                blk.printed_page = printed_page
    return blocks


# ---------------------------------------------------------------- 2. headings
def mark_headings(blocks: list[Block]) -> None:
    chapter = 0
    for blk in blocks:
        if blk.heading is None:
            continue
        blk.heading = None
        if m := CHAPTER_RE.match(blk.text):
            if int(m.group(1)) == chapter + 1:
                chapter += 1
                blk.heading = ("chapter", short_title(blk.first_line))
                continue
        if chapter and SUBSECTION_RE.match(blk.text):
            num = blk.text.split()[0]
            # dotted numbers must belong to the current chapter (9.1 inside chapter 9)
            if num[0].isdigit() and not num.startswith(f"{chapter}."):
                continue
            blk.heading = ("sub", short_title(blk.first_line))


# ---------------------------------------------------------------- 3. chunk
def split_long(text: str, limit: int, overlap: int) -> list[str]:
    ids = ENC.encode(text)
    step = limit - overlap
    return [ENC.decode(ids[i:i + limit]) for i in range(0, max(len(ids) - overlap, 1), step)]


def tail(text: str, k: int) -> str:
    ids = ENC.encode(text)
    if len(ids) <= k:
        return text
    cut = ENC.decode(ids[-k:])
    return cut.split(" ", 1)[1] if " " in cut else cut  # start on a whole word


def build_chunks(blocks: list[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    chapter, sub = "Front matter", ""
    buf: list[str] = []
    buf_page: tuple[int, str | None] | None = None

    def section() -> str:
        return f"{chapter} › {sub}" if sub else chapter

    def flush():
        nonlocal buf, buf_page
        text = "\n".join(buf).strip()
        if text and n_tokens(text) >= MIN_CHUNK_TOKENS:
            chunks.append(Chunk(section(), text, buf_page[0], buf_page[1], n_tokens(text)))
        buf, buf_page = [], None

    for blk in blocks:
        if blk.heading:
            flush()
            kind, title = blk.heading
            if kind == "chapter":
                chapter, sub = title, ""
            else:
                sub = title
        for piece in split_long(blk.text, CHUNK_TOKENS, CHUNK_OVERLAP):
            if buf and n_tokens("\n".join(buf + [piece])) > CHUNK_TOKENS:
                prev = "\n".join(buf)
                flush()
                buf = [tail(prev, CHUNK_OVERLAP)]  # overlap carried into the next chunk
            if buf_page is None:
                buf_page = (blk.pdf_page, blk.printed_page)
            buf.append(piece)
    flush()
    return chunks


def chunk_id(source: str, ch: Chunk, seen: dict[str, int]) -> str:
    base = hashlib.sha256(f"{source}|{ch.section}|{ch.text}".encode()).hexdigest()[:32]
    seen[base] = seen.get(base, 0) + 1  # identical text twice in one section
    return base if seen[base] == 1 else f"{base}-{seen[base]}"


# ---------------------------------------------------------------- 4. embed
def embed(texts: list[str]) -> list[list[float]]:
    out = []
    with httpx.Client(timeout=120) as client:
        for i in range(0, len(texts), EMBED_BATCH):
            r = client.post(f"{OLLAMA_URL}/api/embed",
                            json={"model": EMBED_MODEL, "input": texts[i:i + EMBED_BATCH]})
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
            print(f"  embedded {min(i + EMBED_BATCH, len(texts))}/{len(texts)}", end="\r")
    print()
    return out


def embed_text(ch: Chunk) -> str:
    return f"{DOC_PREFIX}{ch.section}\n{ch.text}"


# ---------------------------------------------------------------- 5. store
def store(source: str, chunks: list[Chunk]) -> None:
    import numpy as np
    from db import connect, init_schema

    seen: dict[str, int] = {}
    rows = [(chunk_id(source, ch, seen), i, ch) for i, ch in enumerate(chunks)]

    with connect() as conn:
        init_schema(conn)
        existing = {r[0] for r in conn.execute("SELECT id FROM chunks WHERE source = %s", (source,))}
        new = [(cid, i, ch) for cid, i, ch in rows if cid not in existing]
        stale = existing - {cid for cid, _, _ in rows}

        print(f"{len(chunks)} chunks: {len(new)} new, {len(rows) - len(new)} unchanged, "
              f"{len(stale)} stale")
        vectors = embed([embed_text(ch) for _, _, ch in new]) if new else []

        with conn.transaction():
            for (cid, i, ch), vec in zip(new, vectors):
                conn.execute(
                    """INSERT INTO chunks (id, source, chunk_index, pdf_page, printed_page,
                                           section, content, token_count, embedding)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (cid, source, i, ch.pdf_page, ch.printed_page, ch.section, ch.text,
                     ch.tokens, np.array(vec)))
            # unchanged chunks may have moved position
            for cid, i, _ in rows:
                if cid in existing:
                    conn.execute("UPDATE chunks SET chunk_index = %s WHERE id = %s", (i, cid))
            if stale:
                conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (list(stale),))

        total = conn.execute("SELECT count(*) FROM chunks WHERE source = %s", (source,)).fetchone()[0]
        print(f"done: {total} chunks stored for {source}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="chunk only; no Ollama/DB")
    args = ap.parse_args()

    if not PDF_PATH.exists():
        sys.exit(f"PDF not found: {PDF_PATH}")
    t0 = time.time()
    doc = pymupdf.open(PDF_PATH)
    blocks = extract_blocks(doc)
    mark_headings(blocks)
    chunks = build_chunks(blocks)

    sizes = [c.tokens for c in chunks]
    print(f"{PDF_PATH.name}: {doc.page_count} pages, {len(blocks)} blocks, "
          f"{len({c.section for c in chunks})} sections, {len(chunks)} chunks "
          f"(tokens min {min(sizes)} / avg {sum(sizes) // len(sizes)} / max {max(sizes)})")

    if args.dry_run:
        for c in chunks[::max(len(chunks) // 8, 1)]:
            print(f"\n--- p.{c.printed_page} (PDF {c.pdf_page}) | {c.section} | {c.tokens} tok\n{c.text[:300]}")
        return
    store(PDF_PATH.name, chunks)
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
