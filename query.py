#!/usr/bin/env python3
"""Ask a question; print the top-k chunks with source and page.

    python query.py "What is the FL approval number for the Impervia sliding patio door?"
    python query.py -k 8 --rerank "Compare the solid frame colors"
    python query.py                       # interactive prompt
    python query.py --store postgres "..."   # search pgvector instead of the local index
    python query.py --answer --rerank "..."  # write a cited answer with Claude, or abstain

If the local index is missing or stale (documents changed), it is rebuilt
in-process first, so this works without running ingest.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

import anthropic

import rag
from answer import AnswerResult, generate_answer
from ingest import DEFAULT_INDEX, ingest
from screen import DATABASE_URL, DEFAULT_DOCS_DIR, Chunk, vector_to_list

# Cross-encoder logit below which we warn that the documents probably don't
# contain the answer. Calibrated on SAMPLE_QUESTIONS.md (python evaluate.py):
# the 8 answerable questions' top hits score 4.8 to 8.3, while the out-of-scope
# "cost per square foot" question scores -1.4. 0 sits in that gap. It's
# calibrated on 9 questions, so treat it as a starting point, not a tuned value.
NO_ANSWER_THRESHOLD = 0.0

# How many pgvector results the cross-encoder re-scores with --rerank.
PG_RERANK_CANDIDATES = 20


# A template placeholder typed as the question. Example: "<question>" or "<your question here>"
_PLACEHOLDER = re.compile(r"^\s*<[^<>]*>\s*$")


# Check that the input is worth searching for, before any search or API call.
# Blank input and copied template placeholders ("<question>") are rejected,
# because retrieval always returns something and the model would then answer
# about whatever came back.
#   question:  the text the user entered. Example: "<question>"
# Returns the reason it isn't a usable question, or None if it is.
# Example: "it looks like a template placeholder (\"<question>\"); type the actual question."
def question_problem(question: str) -> str | None:
    if not question.strip():
        return "the question is empty."
    if _PLACEHOLDER.match(question):
        return (f'it looks like a template placeholder ("{question.strip()}"); '
                "type the actual question.")
    if not any(ch.isalpha() for ch in question):
        return "it contains no words."
    return None


# Find the chunks nearest a question inside Postgres, with pgvector's cosine
# distance operator (<=>), so the database does the vector search.
#   question:  the question. Example: "Which Impervia windows use the Easy-Slide Operator?"
#   k:         how many rows to return. Example: 5
#   url:       the database connection string.
#              Example: "postgresql://postgres:postgres@localhost:5432/screen"
# Returns hits, nearest first, with cosine similarity as their score.
def pg_dense_search(question: str, k: int, url: str = DATABASE_URL) -> list[rag.Hit]:
    import numpy as np
    import psycopg
    from pgvector.psycopg import register_vector

    query = np.array(rag.embed_texts([question], is_query=True)[0])
    with psycopg.connect(url) as conn:
        register_vector(conn)
        rows = conn.execute(
            "SELECT id, text, metadata, embedding, 1 - (embedding <=> %s) AS similarity "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s", (query, query, k)).fetchall()
    return [rag.Hit(Chunk(row[0], row[1], vector_to_list(row[3]), row[2]),
                    row[4], row[4], 0.0)
            for row in rows]


# Search the pgvector store, optionally reranking its candidates with the
# cross-encoder (which runs in Python, not in the database).
#   question:  the question.
#   k:         how many results to return. Example: 5
#   rerank:    re-score PG_RERANK_CANDIDATES database results before taking the top k.
# Returns up to k hits, best first.
def pg_search(question: str, k: int, rerank: bool) -> list[rag.Hit]:
    if not rerank:
        return pg_dense_search(question, k)
    candidates = pg_dense_search(question, max(k, PG_RERANK_CANDIDATES))
    return rag.search(question, [hit.chunk for hit in candidates], k=k, mode="dense", rerank=True)


# Run one question against the store the user chose.
#   question:  the question.
#   chunks:    the local index's chunks, or None when searching Postgres.
#   args:      the parsed command line (store, k, mode, rerank).
# Returns up to args.k hits, best first.
def retrieve(question: str, chunks: list[Chunk] | None, args: argparse.Namespace) -> list[rag.Hit]:
    if args.store == "postgres":
        return pg_search(question, args.k, args.rerank)
    return rag.search(question, chunks, k=args.k, mode=args.mode, rerank=args.rerank)


# Decide whether the results look unable to answer the question: the best
# chunk's cross-encoder score is below NO_ANSWER_THRESHOLD. Without --rerank
# there is no calibrated score, so this never fires.
#   hits:  the results, best first.
# Returns True if the user should be warned.
def is_low_confidence(hits: list[rag.Hit]) -> bool:
    return bool(hits) and hits[0].rerank is not None and hits[0].rerank < NO_ANSWER_THRESHOLD


# Format a hit's scores for display, so a reader can see why it ranked where it did.
#   hit:  the result.
# Returns the score line.
# Example: "score=4.8016 cos=0.733 bm25=6.23 rerank=4.80"
def format_scores(hit: rag.Hit) -> str:
    scores = f"score={hit.score:.4f} cos={hit.dense:.3f} bm25={hit.lexical:.2f}"
    if hit.rerank is not None:
        scores += f" rerank={hit.rerank:.2f}"
    return scores


# Print one result: where it comes from, its scores, then its text wrapped to
# the terminal width. The chunk's first line (its context header) is skipped
# because the location line already says the same.
#   rank:   its position in the results, from 1. Example: 1
#   hit:    the result.
#   width:  the line width to wrap to. Example: 110
def print_hit(rank: int, hit: rag.Hit, width: int) -> None:
    meta = hit.chunk.metadata
    print(f"\n#{rank}  {meta.get('source')}  page {meta.get('page')}  "
          f"[{meta.get('chunk_type')}] {meta.get('section') or ''}\n    {format_scores(hit)}")
    for line in hit.chunk.text.splitlines()[1:]:
        print(textwrap.fill(line, width, initial_indent="    ", subsequent_indent="      "))


# Print a question and its results for a person to read, with a warning first
# when the documents probably don't contain the answer.
#   question:  the question.
#   hits:      the results, best first.
#   width:     the line width to wrap to. Example: 110
def print_hits(question: str, hits: list[rag.Hit], width: int) -> None:
    print(f"\nQ: {question}")
    if is_low_confidence(hits):
        print("  ! Low confidence: no chunk looks like it answers this. The documents "
              "probably don't contain the answer; results below are only loosely related.")
    for rank, hit in enumerate(hits, 1):
        print_hit(rank, hit, width)


# Describe where a cited chunk comes from, for the answer's source list.
#   hit:  the cited chunk.
# Returns one line. Example: "impervia-spec-sheet-pros.pdf, page 2 (Product Specifications)"
def citation_line(hit: rag.Hit) -> str:
    meta = hit.chunk.metadata
    section = f" ({meta['section']})" if meta.get("section") else ""
    return f"{meta.get('source')}, page {meta.get('page')}{section}"


# Print a generated answer and the sources it cites, or, when the model
# abstained, what the documents don't cover.
#   result:  the generated answer.
#   width:   the line width to wrap to. Example: 110
def print_answer(result: AnswerResult, width: int) -> None:
    print(f"\nQ: {result.question}")
    label = "Answer: " if result.answerable else "Not in the documents: "
    print(textwrap.fill(label + result.answer, width, subsequent_indent="  "))
    if result.citations:
        print("Sources:")
        for number, hit in enumerate(result.citations, 1):
            print(f"  [{number}] {citation_line(hit)}")


# Convert a generated answer into a JSON-ready dict.
#   result:  the generated answer, or None when no answer was requested.
# Returns the dict, or None.
# Example: {"answerable": true, "answer": "39352 ...", "stop_reason": "end_turn",
#           "model": "claude-opus-5-6", "citations": [{"id": "...", "source": "...", "page": 2}]}
def answer_to_dict(result: AnswerResult | None) -> dict | None:
    if result is None:
        return None
    citations = [{"id": hit.chunk.id, "source": hit.chunk.metadata.get("source"),
                  "page": hit.chunk.metadata.get("page")} for hit in result.citations]
    return {"answerable": result.answerable, "answer": result.answer,
            "stop_reason": result.stop_reason, "model": result.model, "citations": citations}


# Format a question, its results and any generated answer as JSON, for other
# programs (--json).
#   question:  the question.
#   hits:      the results, best first.
#   result:    the generated answer, or None without --answer.
# Returns the JSON text.
# Example: {"question": "...", "answer": null, "hits": [{"rank": 1, "id": "...",
#           "source": "...", "page": 2, "score": 0.0323, "rerank": null, "text": "..."}]}
def hits_to_json(question: str, hits: list[rag.Hit], result: AnswerResult | None = None) -> str:
    results = [{"rank": rank, "id": hit.chunk.id, "source": hit.chunk.metadata.get("source"),
                "page": hit.chunk.metadata.get("page"), "score": hit.score,
                "rerank": hit.rerank, "text": hit.chunk.text}
               for rank, hit in enumerate(hits, 1)]
    return json.dumps({"question": question, "answer": answer_to_dict(result), "hits": results},
                      indent=2)


# Generate an answer, turning API failures into a short message and exit
# instead of a traceback. Most specific failures first.
#   question:  the question.
#   hits:      the retrieved chunks, best first.
# Returns the AnswerResult; exits with status 1 on an API failure.
def generate_or_exit(question: str, hits: list[rag.Hit]) -> AnswerResult:
    try:
        return generate_answer(question, hits)
    except anthropic.AuthenticationError:
        sys.exit("Anthropic API rejected the credentials. Run `ant auth login`, "
                 "or set ANTHROPIC_API_KEY to a valid key.")
    except anthropic.RateLimitError:
        sys.exit("Anthropic API rate limit reached, even after retries. Try again shortly.")
    except anthropic.APIStatusError as error:
        sys.exit(f"Anthropic API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Couldn't reach the Anthropic API. Check the network connection.")
    except anthropic.AnthropicError as error:
        sys.exit(f"Couldn't call the Anthropic API ({error}). "
                 "Run `ant auth login`, or set ANTHROPIC_API_KEY.")
    except TypeError as error:
        # With no credentials at all, the SDK raises TypeError("Could not
        # resolve authentication method ...") when the request is built.
        if "authentication method" not in str(error):
            raise
        sys.exit("No Anthropic API credentials found. Run `ant auth login`, "
                 "or set ANTHROPIC_API_KEY.")


# Answer one question: check it, retrieve, optionally generate a grounded
# answer, then print as text or JSON.
#   question:  the question.
#   chunks:    the local index's chunks, or None when searching Postgres.
#   args:      the parsed command line.
# Returns False if the question was rejected (nothing searched), True otherwise.
def answer(question: str, chunks: list[Chunk] | None, args: argparse.Namespace) -> bool:
    if problem := question_problem(question):
        print(f"Not searched: {problem}", file=sys.stderr)
        return False
    hits = retrieve(question, chunks, args)
    result = generate_or_exit(question, hits) if args.answer else None
    if args.json:
        print(hits_to_json(question, hits, result))
    elif result is not None:
        print_answer(result, args.width)
    else:
        print_hits(question, hits, args.width)
    return True


# Prompt for questions until the user ends input (Ctrl-D) or interrupts
# (Ctrl-C), answering each one. Blank lines are ignored.
#   chunks:  the local index's chunks, or None when searching Postgres.
#   args:    the parsed command line.
def ask_interactively(chunks: list[Chunk] | None, args: argparse.Namespace) -> None:
    while True:
        try:
            question = input("\nquestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question:
            answer(question, chunks, args)


# Read the command line.
# Returns the parsed arguments: question (words of the question, empty for
# interactive mode), k (results to return, example: 5), mode ("hybrid" or
# "dense"), rerank, store ("file" or "postgres"), docs, index, json, width and
# answer (write a cited answer with Claude instead of listing chunks).
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the document store.")
    parser.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    parser.add_argument("-k", type=int, default=5, help="number of chunks to return")
    parser.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid",
                        help="hybrid = dense + BM25 fused with RRF (default); dense = cosine only")
    parser.add_argument("--rerank", action="store_true",
                        help="rerank top candidates with a local cross-encoder (enables the "
                             "'not in the documents' warning)")
    parser.add_argument("--store", choices=["file", "postgres"], default="file")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--width", type=int, default=110)
    parser.add_argument("--answer", action="store_true",
                        help="write a cited answer from the retrieved chunks with Claude, or say "
                             "the documents don't contain it (needs Anthropic API credentials)")
    return parser.parse_args()


# Entry point: check the question on the command line, load the local index
# (unless searching Postgres), then answer it, or prompt for questions if
# none was given. Exits with status 1 for an unusable question.
def main() -> None:
    args = parse_args()
    question = " ".join(args.question)
    if args.question and (problem := question_problem(question)):
        sys.exit(f"Not searched: {problem}")
    chunks = None if args.store == "postgres" else ingest(args.docs, args.index)
    if args.question:
        answer(question, chunks, args)
    else:
        ask_interactively(chunks, args)


if __name__ == "__main__":
    main()
