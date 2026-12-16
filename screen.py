#!/usr/bin/env python3
"""AI backend developer screening exercise.

Goal
----
Ingest the documents in ``docs/`` into an in-memory vector store: split each
document into sensible chunks, embed each chunk, and keep the chunk text,
embedding and metadata together in memory.

What you need to do
-------------------
Fill in every function marked ``TODO(candidate)``:

  1. ``load_documents``  - read the files from the docs folder
  2. ``chunk_text``      - split a document into chunks (this is the part we
                           care about most; justify your strategy in comments)
  3. ``embed_texts``     - turn chunk texts into embedding vectors
  4. ``ingest``          - wire it all together and fill ``STORE``

``display_store`` is already provided and prints whatever you put in ``STORE``,
so you can check your work. Do not change the ``Chunk`` fields it relies on,
but you may add extra metadata keys.

Run
---
    python screen.py                  # ingest ./docs and display the store
    python screen.py --docs other/    # use another folder
    python screen.py --full           # show full chunk text and all vector values
    python screen.py --store postgres # also persist to / read back from pgvector
                                      # (start it first: docker compose up -d --wait)

You may use any libraries or embedding provider you like (add them to
``requirements.txt``). If you have no API access, a local model is fine, and a
clearly-labelled fake embedding is acceptable as a last resort - tell us why.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DOCS_DIR = Path(__file__).parent / "docs"
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/screen"
)


# --------------------------------------------------------------------------- #
# Data model (provided)
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    """A source document loaded from disk."""

    path: Path
    text: str


@dataclass
class Chunk:
    """One embedded chunk held in memory."""

    id: str                          # unique, stable id, e.g. "<doc>::<index>"
    text: str                        # the chunk content
    embedding: list[float]           # the vector for ``text``
    metadata: dict[str, Any] = field(default_factory=dict)
    # Suggested metadata: source, chunk_index, char_start, char_end, section
    # heading, token_count ... add whatever you think is useful for retrieval.


# The in-memory store. ``ingest`` must populate this.
STORE: list[Chunk] = []


# --------------------------------------------------------------------------- #
# Implemented in rag.py (shared with ingest.py / query.py); thin wrappers here
# so ``python screen.py`` keeps working as the original entry point.
# --------------------------------------------------------------------------- #
def load_documents(docs_dir: Path) -> list[Document]:
    """Read every supported file (.pdf/.md/.txt, recursive, sorted) under ``docs_dir``.

    PDFs are parsed layout-aware (columns, tables, footnotes); ``text`` here is
    a flattened view for inspection. Chunking works from the parsed structure.
    """
    import rag

    docs = []
    for path in rag.list_documents(docs_dir):
        parsed = rag.parse_document(path)
        if parsed is None:
            continue
        text = "\n\n".join(c["text"] for c in rag.chunk_document(parsed))
        docs.append(Document(path=path, text=text))
    return docs


def chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    """Structure-aware chunking for plain text; PDFs use rag.chunk_document."""
    import rag

    return rag.chunk_text(text, source)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Local BAAI/bge-small-en-v1.5 embeddings (384-d, normalised), batched."""
    import rag

    return rag.embed_texts(texts)


def ingest(docs_dir: Path) -> None:
    """Load, chunk and embed all documents into ``STORE``. Idempotent: chunk
    ids are deterministic and existing ids are replaced, never duplicated."""
    import rag

    fresh = {c.id: c for c in rag.build_chunks(docs_dir)}
    STORE[:] = [c for c in STORE if c.id not in fresh] + list(fresh.values())


# --------------------------------------------------------------------------- #
# Display (provided)
# --------------------------------------------------------------------------- #
def display_store(store: list[Chunk] | None = None, full: bool = False,
                  preview_chars: int = 80, preview_dims: int = 6) -> None:
    """Pretty-print the in-memory embeddings and their metadata."""
    store = STORE if store is None else store
    if not store:
        print("The store is empty - nothing has been ingested yet.")
        return

    dims = {len(c.embedding) for c in store}
    sources = {c.metadata.get("source", "?") for c in store}
    lengths = [len(c.text) for c in store]
    print("=" * 72)
    print(f"Chunks: {len(store)}   Sources: {len(sources)}   "
          f"Embedding dims: {sorted(dims)}")
    print(f"Chunk length (chars): min={min(lengths)} "
          f"avg={sum(lengths) // len(lengths)} max={max(lengths)}")
    if len(dims) > 1:
        print("WARNING: inconsistent embedding dimensionality!")
    print("=" * 72)

    for i, c in enumerate(store):
        text = c.text.replace("\n", "\\n")
        if not full and len(text) > preview_chars:
            text = text[:preview_chars] + "..."
        vec = c.embedding if full else c.embedding[:preview_dims]
        vec_str = ", ".join(f"{v:.4f}" for v in vec)
        if not full and len(c.embedding) > preview_dims:
            vec_str += ", ..."
        norm = sum(v * v for v in c.embedding) ** 0.5
        print(f"[{i}] id={c.id}")
        print(f"    text     : {text}")
        print(f"    embedding: dim={len(c.embedding)} norm={norm:.4f} [{vec_str}]")
        for k, v in sorted(c.metadata.items()):
            print(f"    meta.{k}: {v}")
        print("-" * 72)


# --------------------------------------------------------------------------- #
# Optional Postgres / pgvector store (provided)
#
# Use it or ignore it: ``ingest`` still fills the in-memory ``STORE``. With
# ``--store postgres`` the chunks in ``STORE`` are additionally upserted into
# the ``chunks`` table (idempotent on ``id``) and then read back for display.
# Start the database with: docker compose up -d --wait
# --------------------------------------------------------------------------- #
def pg_save(chunks: list[Chunk], url: str = DATABASE_URL) -> None:
    """Upsert ``chunks`` into Postgres, creating the table if needed."""
    import psycopg
    from pgvector.psycopg import register_vector

    if not chunks:
        return
    dim = len(chunks[0].embedding)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        # NOTE: the vector column dimension is fixed when the table is created.
        # If you change embedding models, run: docker compose down -v
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS chunks ("
            f"id text PRIMARY KEY, text text NOT NULL, "
            f"metadata jsonb NOT NULL DEFAULT '{{}}', embedding vector({dim}))"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, text, metadata, embedding) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "text = EXCLUDED.text, metadata = EXCLUDED.metadata, "
                "embedding = EXCLUDED.embedding",
                [(c.id, c.text, json.dumps(c.metadata, default=str), c.embedding)
                 for c in chunks],
            )


def pg_load(url: str = DATABASE_URL) -> list[Chunk]:
    """Read all chunks back from Postgres (empty list if table is missing)."""
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(url) as conn:
        register_vector(conn)
        exists = conn.execute("SELECT to_regclass('public.chunks')").fetchone()[0]
        if not exists:
            return []
        rows = conn.execute(
            "SELECT id, text, metadata, embedding FROM chunks ORDER BY id"
        ).fetchall()
    return [Chunk(id=r[0], text=r[1], metadata=r[2],
                  embedding=vector_to_list(r[3])) for r in rows]


def vector_to_list(v: Any) -> list[float]:
    """pgvector >= 0.4 returns a ``Vector`` object (not iterable) when numpy
    isn't registered; older versions return a numpy array or list."""
    if hasattr(v, "to_list"):
        v = v.to_list()
    return [float(x) for x in v]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR,
                        help="folder containing documents to ingest")
    parser.add_argument("--full", action="store_true",
                        help="show full chunk text and complete vectors")
    parser.add_argument("--store", choices=["memory", "postgres"],
                        default="memory",
                        help="memory (default) or also persist to pgvector")
    args = parser.parse_args()

    ingest(args.docs)
    if args.store == "postgres":
        pg_save(STORE)
        print(f"Saved {len(STORE)} chunks to Postgres; displaying rows read back.")
        display_store(pg_load(), full=args.full)
    else:
        display_store(full=args.full)


if __name__ == "__main__":
    main()
