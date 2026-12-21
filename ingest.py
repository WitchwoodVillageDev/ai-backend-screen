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
from screen import DATABASE_URL, DEFAULT_DOCS_DIR, Chunk, display_store, pg_save

# Where the local index is kept.
# Example: /home/user/ai-backend-screen/.index/index.json
DEFAULT_INDEX = Path(__file__).parent / ".index" / "index.json"


# Load the saved index if it was built from the same documents and settings,
# so repeated runs skip the slow parse-and-embed step.
#   index_path:   the index file. Example: Path(".index/index.json")
#   fingerprint:  the fingerprint of the current documents. Example: "1b995c73934b93e9"
# Returns the saved chunks, or None if the index is missing or stale.
def load_current_index(index_path: Path, fingerprint: str) -> list[Chunk] | None:
    chunks = rag.load_index(index_path, fingerprint)
    if chunks is not None:
        rag.log(f"Index {index_path} is up to date ({len(chunks)} chunks, "
                f"fingerprint {fingerprint}).")
    return chunks


# Parse, chunk and embed the documents, then save the result as the index.
#   docs_dir:     the folder of documents. Example: Path("docs")
#   index_path:   where to save the index. Example: Path(".index/index.json")
#   fingerprint:  the fingerprint to record with it. Example: "1b995c73934b93e9"
# Returns the new chunks.
def rebuild_index(docs_dir: Path, index_path: Path, fingerprint: str) -> list[Chunk]:
    started = time.time()
    rag.log(f"Ingesting {docs_dir} with {rag.EMBED_MODEL} ...")
    chunks = rag.build_chunks(docs_dir)
    rag.save_index(chunks, index_path, fingerprint)
    rag.log(f"Stored {len(chunks)} chunks in {index_path} ({time.time() - started:.1f}s).")
    return chunks


# Get the chunks for a folder of documents: reuse the saved index when it is
# current, otherwise rebuild it. query.py and evaluate.py call this too, so
# they work without running ingest.py first. Idempotent: the same documents
# always give the same chunk ids.
#   docs_dir:    the folder of documents. Example: Path("docs")
#   index_path:  the index file. Example: Path(".index/index.json")
#   force:       rebuild even if the index is current.
# Returns the chunks, embedded.
def ingest(docs_dir: Path, index_path: Path = DEFAULT_INDEX, force: bool = False) -> list[Chunk]:
    fingerprint = rag.fingerprint(rag.list_documents(docs_dir))
    if not force and (chunks := load_current_index(index_path, fingerprint)) is not None:
        return chunks
    return rebuild_index(docs_dir, index_path, fingerprint)


# Delete database rows for chunks that no longer exist, so re-ingesting after
# a document edit leaves no stale chunks to be retrieved.
#   conn:       an open psycopg connection.
#   chunk_ids:  ids of the chunks that should remain.
#               Example: ["impervia-spec-sheet-pros::007::3fa1c09b", ...]
def delete_stale_rows(conn, chunk_ids: list[str]) -> None:
    conn.execute("DELETE FROM chunks WHERE NOT (id = ANY(%s))", (chunk_ids,))


# Create an HNSW index on the embedding column if it doesn't exist, so cosine
# search stays fast as the table grows.
#   conn:  an open psycopg connection.
def ensure_vector_index(conn) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                 "ON chunks USING hnsw (embedding vector_cosine_ops)")


# Make the pgvector table hold exactly these chunks: upsert them with the
# provided pg_save, delete the rest, and index the embeddings.
#   chunks:  the chunks to store.
#   url:     the database connection string.
#            Example: "postgresql://postgres:postgres@localhost:5432/screen"
def pg_replace(chunks: list[Chunk], url: str = DATABASE_URL) -> None:
    import psycopg

    pg_save(chunks, url)
    with psycopg.connect(url, autocommit=True) as conn:
        delete_stale_rows(conn, [chunk.id for chunk in chunks])
        ensure_vector_index(conn)


# Read the command line.
# Returns the parsed arguments: docs (folder, example: Path("docs")), index
# (index file), store ("file" or "postgres"), force (rebuild even if current),
# show (print the stored chunks) and full (with show: full text and vectors).
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="local index file")
    parser.add_argument("--store", choices=["file", "postgres"], default="file",
                        help="file (default) or also upsert into pgvector")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    parser.add_argument("--show", action="store_true", help="print the stored chunks")
    parser.add_argument("--full", action="store_true", help="with --show: full text and vectors")
    return parser.parse_args()


# Entry point: build or refresh the index, optionally mirror it into
# Postgres, and optionally print it.
def main() -> None:
    args = parse_args()
    chunks = ingest(args.docs, args.index, args.force)
    if args.store == "postgres":
        pg_replace(chunks)
        rag.log(f"Upserted {len(chunks)} chunks into Postgres ({DATABASE_URL}).")
    if args.show:
        display_store(chunks, full=args.full)


if __name__ == "__main__":
    main()
