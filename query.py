#!/usr/bin/env python3
"""Ask a question; print the top-k chunks with source and page.

    python query.py "What is the FL approval number for the Impervia sliding patio door?"
    python query.py -k 8 --rerank "Compare the solid frame colors"
    python query.py                       # interactive prompt
    python query.py --store postgres "..."   # search pgvector instead of the local index

If the local index is missing or stale (documents changed), it is rebuilt
in-process first, so this works without running ingest.py.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import rag
from ingest import DEFAULT_INDEX, ingest
from screen import DATABASE_URL, DEFAULT_DOCS_DIR, Chunk, vector_to_list

# Cross-encoder logit below which we warn that the documents probably don't
# contain the answer. Calibrated on SAMPLE_QUESTIONS.md (python evaluate.py):
# the 8 answerable questions' top hits score 4.8 to 8.3, while the out-of-scope
# "cost per square foot" question scores -1.4. 0 sits in that gap. It's
# calibrated on 9 questions, so treat it as a starting point, not a tuned value.
NO_ANSWER_THRESHOLD = 0.0


def pg_dense_search(question: str, k: int, url: str = DATABASE_URL) -> list[rag.Hit]:
    """Cosine search done inside Postgres with pgvector's <=> operator."""
    import psycopg
    from pgvector.psycopg import register_vector
    import numpy as np

    q = np.array(rag.embed_texts([question], is_query=True)[0])
    with psycopg.connect(url) as conn:
        register_vector(conn)
        rows = conn.execute(
            "SELECT id, text, metadata, embedding, 1 - (embedding <=> %s) AS sim "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s", (q, q, k)).fetchall()
    return [rag.Hit(Chunk(r[0], r[1], vector_to_list(r[3]), r[2]), r[4], r[4], 0.0)
            for r in rows]


def run(question: str, chunks: list[Chunk] | None, args) -> list[rag.Hit]:
    if args.store == "postgres":
        hits = pg_dense_search(question, max(args.k, 20) if args.rerank else args.k)
        if args.rerank:   # rerank the pgvector candidates with the cross-encoder
            hits = rag.search(question, [h.chunk for h in hits], k=args.k, mode="dense", rerank=True)
        return hits
    return rag.search(question, chunks, k=args.k, mode=args.mode, rerank=args.rerank)


def print_hits(question: str, hits: list[rag.Hit], width: int) -> None:
    print(f"\nQ: {question}")
    if hits and hits[0].rerank is not None and hits[0].rerank < NO_ANSWER_THRESHOLD:
        print("  ! Low confidence: no chunk looks like it answers this. The documents "
              "probably don't contain the answer; results below are only loosely related.")
    for rank, h in enumerate(hits, 1):
        m = h.chunk.metadata
        scores = f"score={h.score:.4f} cos={h.dense:.3f} bm25={h.lexical:.2f}"
        if h.rerank is not None:
            scores += f" rerank={h.rerank:.2f}"
        print(f"\n#{rank}  {m.get('source')}  page {m.get('page')}  "
              f"[{m.get('chunk_type')}] {m.get('section') or ''}\n    {scores}")
        for line in h.chunk.text.splitlines()[1:]:          # line 0 is the context header
            print(textwrap.fill(line, width, initial_indent="    ", subsequent_indent="      "))


def main() -> None:
    ap = argparse.ArgumentParser(description="Query the document store.")
    ap.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    ap.add_argument("-k", type=int, default=5, help="number of chunks to return")
    ap.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid",
                    help="hybrid = dense + BM25 fused with RRF (default); dense = cosine only")
    ap.add_argument("--rerank", action="store_true",
                    help="rerank top candidates with a local cross-encoder (enables the "
                         "'not in the documents' warning)")
    ap.add_argument("--store", choices=["file", "postgres"], default="file")
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--width", type=int, default=110)
    args = ap.parse_args()

    chunks = None if args.store == "postgres" else ingest(args.docs, args.index)
    questions = [" ".join(args.question)] if args.question else None

    def answer(q: str) -> None:
        hits = run(q, chunks, args)
        if args.json:
            print(json.dumps({"question": q, "hits": [
                {"rank": i, "id": h.chunk.id, "source": h.chunk.metadata.get("source"),
                 "page": h.chunk.metadata.get("page"), "score": h.score, "rerank": h.rerank,
                 "text": h.chunk.text} for i, h in enumerate(hits, 1)]}, indent=2))
        else:
            print_hits(q, hits, args.width)

    if questions:
        for q in questions:
            answer(q)
        return
    while True:                                   # interactive mode
        try:
            q = input("\nquestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q:
            answer(q)


if __name__ == "__main__":
    main()
