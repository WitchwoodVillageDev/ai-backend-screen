#!/usr/bin/env python3
"""Parse, chunk, embed and store the documents in ``docs/``.

    python ingest.py                     # -> .index/index.json (local vector store)
    python ingest.py --show              # also pretty-print the store
    python ingest.py --store postgres    # also upsert into pgvector (docker compose up -d --wait)

The local index is a plain JSON file holding chunk text, metadata and
embeddings. ``query.py`` loads it (or rebuilds it if the documents changed),
so ingest and query can run as separate processes without a database.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import rag
from screen import DATABASE_URL, DEFAULT_DOCS_DIR, display_store, pg_save

DEFAULT_INDEX = Path(__file__).parent / ".index" / "index.json"


def ingest(docs_dir: Path, index_path: Path = DEFAULT_INDEX, force: bool = False) -> list:
    """Build (or reuse) the index for ``docs_dir``. Idempotent: same docs => same ids."""
    fp = rag.fingerprint(rag.list_documents(docs_dir))
    if not force and (chunks := rag.load_index(index_path, fp)) is not None:
        rag.log(f"Index {index_path} is up to date ({len(chunks)} chunks, fingerprint {fp}).")
        return chunks
    t0 = time.time()
    rag.log(f"Ingesting {docs_dir} with {rag.EMBED_MODEL} ...")
    chunks = rag.build_chunks(docs_dir)
    rag.save_index(chunks, index_path, fp)
    rag.log(f"Stored {len(chunks)} chunks in {index_path} ({time.time() - t0:.1f}s).")
    return chunks


def pg_replace(chunks: list, url: str = DATABASE_URL) -> None:
    """Upsert into pgvector, then delete rows for chunks that no longer exist,
    so re-ingesting after a document edit leaves no stale chunks behind."""
    import psycopg

    pg_save(chunks, url)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DELETE FROM chunks WHERE NOT (id = ANY(%s))", ([c.id for c in chunks],))
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                     "ON chunks USING hnsw (embedding vector_cosine_ops)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="local index file")
    ap.add_argument("--store", choices=["file", "postgres"], default="file",
                    help="file (default) or also upsert into pgvector")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--show", action="store_true", help="print the stored chunks")
    ap.add_argument("--full", action="store_true", help="with --show: full text and vectors")
    args = ap.parse_args()

    chunks = ingest(args.docs, args.index, args.force)
    if args.store == "postgres":
        pg_replace(chunks)
        rag.log(f"Upserted {len(chunks)} chunks into Postgres ({DATABASE_URL}).")
    if args.show:
        display_store(chunks, full=args.full)


if __name__ == "__main__":
    main()
