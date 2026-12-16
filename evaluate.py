#!/usr/bin/env python3
"""Score retrieval against the answer key in SAMPLE_QUESTIONS.md.

    python evaluate.py              # compare dense / hybrid / hybrid+rerank at k=5
    python evaluate.py -k 3 -v      # verbose: show where each expected page ranked

For each question the key lists expected (source, page) targets, e.g. Q4 =
impervia p1 *and* p3, Q8 = defender p2 *and* impervia p2.

* all@k  – every expected target appears in the top-k (strict)
* any@k  – at least one expected target appears in the top-k
* MRR    – 1 / rank of the first chunk that hits any target
* evid@k – the top-k contains the *evidence* for the answer, intact in one
           chunk (see EVIDENCE); the metric that matters for a downstream LLM
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import rag
from ingest import DEFAULT_INDEX, ingest
from screen import DEFAULT_DOCS_DIR

KEY = Path(__file__).parent / "SAMPLE_QUESTIONS.md"
ALIASES = {"defender": "defender-series-vinyl-windows-spec-sheet.pdf",
           "impervia": "impervia-spec-sheet-pros.pdf"}


# Evidence needed to actually answer each question, transcribed from the
# "Answer" column of SAMPLE_QUESTIONS.md. Each group is (source or None, terms):
# all terms must appear together in ONE retrieved chunk from that source. This
# is stricter than the page check: it fails if a table row is split from its
# style name, or a footnote lands in a chunk without its claim.
EVIDENCE: dict[int, list[tuple[str | None, list[str]]]] = {
    1: [("defender", ["18 insulating air chambers"])],
    2: [("defender", ["double", "53.125"])],
    3: [("defender", ["screen will not stop child or pet"])],
    4: [("impervia", ["73x", "andersen"]), ("impervia", ["astm d256", "10 samples"])],
    5: [("impervia", ["-40", "180"])],
    6: [("impervia", ["easy-slide operator", "casement and awning"]), ("impervia", ["fold-away crank"])],
    7: [("impervia", ["sliding patio door", "39352"])],
    8: [("defender", ["solid color frame", "white", "bronze"]),
        ("impervia", ["solid-color", "white", "brown", "black"])],
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("- ", "-"))


def evidence_found(qid: int, hits: list) -> bool:
    for alias, terms in EVIDENCE.get(qid, []):
        if not any((alias is None or h.chunk.metadata["source"] == ALIASES[alias])
                   and all(t in _norm(h.chunk.text) for t in terms) for h in hits):
            return False
    return True


def load_key(path: Path = KEY) -> tuple[list[dict], list[str]]:
    questions, negatives = [], []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0].isdigit():
            sources = [ALIASES[s.strip()] for s in cells[2].split("+")]
            pages = [int(p) for p in re.findall(r"\d+", cells[3])]
            targets = {(s, p) for s in sources for p in pages}
            questions.append({"id": int(cells[0]), "question": cells[1], "targets": targets})
        elif len(cells) == 2 and cells[0].endswith("?") and "Question" not in cells[0]:
            negatives.append(cells[0])
    return questions, negatives


def naive_chunks(docs_dir: Path, size: int = 800, overlap: int = 100) -> list:
    """Baseline for comparison: raw page text, fixed-size character windows.

    This is the "default tutorial" pipeline (no layout, table or footnote
    handling) and shows what the structure-aware chunker buys.
    """
    import pdfplumber
    from screen import Chunk

    out = []
    for path in rag.list_documents(docs_dir):
        with pdfplumber.open(path) as pdf:
            for page_no, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                for i, start in enumerate(range(0, max(len(text), 1), size - overlap)):
                    piece = text[start:start + size]
                    if piece.strip():
                        out.append(Chunk(f"{path.stem}::{page_no}::{i}", piece, [],
                                         {"source": path.name, "page": page_no}))
    for c, v in zip(out, rag.embed_texts([c.text for c in out])):
        c.embedding = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    chunks = ingest(DEFAULT_DOCS_DIR, DEFAULT_INDEX)
    questions, negatives = load_key()
    baseline = naive_chunks(DEFAULT_DOCS_DIR)
    configs = [("naive+dense", "dense", False, baseline),
               ("naive+rerank", "hybrid", True, baseline),
               ("dense", "dense", False, chunks), ("hybrid", "hybrid", False, chunks),
               ("hybrid+rerank", "hybrid", True, chunks)]

    print(f"{len(chunks)} structured chunks ({len(baseline)} naive baseline chunks), "
          f"{len(questions)} questions, k={args.k}\n")
    header = (f"{'config':<15}{'all@k':>7}{'any@k':>7}{'MRR':>6}{'evid@k':>8}"
              f"   per-question evidence@k")
    print(header)
    print("-" * len(header))
    for name, mode, rerank, corpus in configs:
        all_hits = any_hits = rr = evid = 0.0
        marks, details = [], []
        for q in questions:
            hits = rag.search(q["question"], corpus, k=args.k, mode=mode, rerank=rerank)
            got = [(h.chunk.metadata["source"], h.chunk.metadata["page"]) for h in hits]
            found = q["targets"] & set(got)
            ok = found == q["targets"]
            all_hits += ok
            any_hits += bool(found)
            first = next((i for i, g in enumerate(got, 1) if g in q["targets"]), None)
            rr += 1 / first if first else 0
            has_ev = evidence_found(q["id"], hits)
            evid += has_ev
            marks.append(f"Q{q['id']}{'✓' if has_ev else '✗'}")
            if args.verbose:
                ranks = {t: [i for i, g in enumerate(got, 1) if g == t] for t in sorted(q["targets"])}
                details.append(f"  Q{q['id']}: " + ", ".join(
                    f"{s.split('-')[0]} p{p} @ {r or '-'}" for (s, p), r in ranks.items()))
        n = len(questions)
        print(f"{name:<15}{all_hits / n:>7.2f}{any_hits / n:>7.2f}{rr / n:>6.2f}{evid / n:>8.2f}"
              f"   {' '.join(marks)}")
        for d in details:
            print(d)

    # Negative case: the reranker's top score is the confidence signal.
    if negatives:
        from query import NO_ANSWER_THRESHOLD
        print(f"\nConfidence check (top cross-encoder score; < {NO_ANSWER_THRESHOLD} => 'not in docs'):")
        for q in [x["question"] for x in questions] + negatives:
            top = rag.search(q, chunks, k=1, rerank=True)[0]
            verdict = "NO ANSWER" if top.rerank < NO_ANSWER_THRESHOLD else "answerable"
            tag = "NEG " if q in negatives else "    "
            print(f"  {tag}{top.rerank:7.2f}  {verdict:<10}  {q[:75]}")


if __name__ == "__main__":
    main()
