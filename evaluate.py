#!/usr/bin/env python3
"""Score retrieval against the answer key in SAMPLE_QUESTIONS.md.

    python evaluate.py              # compare all configurations at k=5
    python evaluate.py -k 3 -v      # verbose: show where each expected page ranked
    python evaluate.py --key EXTRA_QUESTIONS.md -k 3   # score another answer key
    python evaluate.py --answers --key EXTRA_QUESTIONS.md   # score generated answers
                                    # (calls the Claude API once per question)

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
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

import rag
from ingest import DEFAULT_INDEX, ingest
from answer import AnswerResult
from query import NO_ANSWER_THRESHOLD, generate_or_exit
from screen import DEFAULT_DOCS_DIR, Chunk

# The answer key this script scores against.
# Example: /home/user/ai-backend-screen/SAMPLE_QUESTIONS.md
KEY = Path(__file__).parent / "SAMPLE_QUESTIONS.md"

# Short document names used in the answer key, mapped to the file names that
# chunks record in metadata["source"].
# Example: "defender" -> "defender-series-vinyl-windows-spec-sheet.pdf"
ALIASES = {"defender": "defender-series-vinyl-windows-spec-sheet.pdf",
           "impervia": "impervia-spec-sheet-pros.pdf"}

# Evidence needed to actually answer each question, transcribed from the
# "Answer" column of SAMPLE_QUESTIONS.md. Used for answer keys that have no
# Evidence column of their own (EXTRA_QUESTIONS.md has one). Each group is (source alias, terms):
# all terms must appear together in ONE retrieved chunk from that source. This
# is stricter than the page check: it fails if a table row is split from its
# style name, or a footnote lands in a chunk without its claim.
# Example: Q2 passes only if a single Defender chunk contains both "double"
# and "53.125", i.e. the Double-Hung row survived intact.
EVIDENCE: dict[int, list[tuple[str, list[str]]]] = {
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


# One answerable question from the answer key.
#   id:       the question number in the key. Example: 4
#   text:     the question as asked.
#             Example: "What temperature range is Impervia fiberglass tested to?"
#   targets:  the (source file, page) pairs a good retrieval must surface.
#             Example: {("impervia-spec-sheet-pros.pdf", 1),
#                       ("impervia-spec-sheet-pros.pdf", 3)}
#   evidence: (source alias, terms) groups; each group's terms must all
#             appear in one retrieved chunk from that source.
#             Example: [("impervia", ["astm d256", "10 samples"])]
@dataclass
class Question:
    id: int
    text: str
    targets: set[tuple[str, int]]
    evidence: list[tuple[str, list[str]]]


# One retrieval setup to compare against the others.
#   name:    label printed in the results table. Example: "hybrid+rerank"
#   mode:    search mode passed to rag.search: "dense" or "hybrid".
#   rerank:  whether to re-score candidates with the cross-encoder.
#   corpus:  the chunks to search, either the structured index or the naive
#            baseline chunks.
@dataclass
class Config:
    name: str
    mode: str
    rerank: bool
    corpus: list[Chunk]


# How one configuration did on one question.
#   all_targets:      every expected (source, page) was retrieved.
#   any_target:       at least one expected (source, page) was retrieved.
#   reciprocal_rank:  1 / rank of the first hit on any target, 0 if none.
#                     Example: first relevant chunk at rank 2 -> 0.5
#   has_evidence:     the answer's evidence sits intact in one retrieved chunk.
#   target_ranks:     for each target, the ranks it was retrieved at.
#                     Example: {("impervia-spec-sheet-pros.pdf", 3): [5]}
@dataclass
class QuestionScore:
    all_targets: bool
    any_target: bool
    reciprocal_rank: float
    has_evidence: bool
    target_ranks: dict[tuple[str, int], list[int]]


# Lower-case a chunk's text and collapse whitespace, so evidence terms match
# regardless of line breaks or the "Double- Hung" spacing some PDFs produce.
#   text:  raw chunk text. Example: "Double- Hung\n53.125\""
# Returns the normalised text. Example: "double-hung 53.125\""
def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("- ", "-"))


# Check whether the retrieved chunks contain the evidence for a question,
# i.e. whether an LLM given these chunks could actually answer it.
#   question:  the question, with its evidence groups.
#   hits:      the chunks retrieved for that question, best first.
# Returns True if every evidence group is fully present in at least one hit
# from the right source.
def evidence_found(question: Question, hits: list[rag.Hit]) -> bool:
    for alias, terms in question.evidence:
        group_found = any(
            hit.chunk.metadata["source"] == ALIASES[alias]
            and all(term in normalise_text(hit.chunk.text) for term in terms)
            for hit in hits)
        if not group_found:
            return False
    return True


# Split one line of a markdown table into its cell values.
#   line:  a line of SAMPLE_QUESTIONS.md.
#          Example: "| 5 | What temperature range ...? | impervia | 1 | -40°F to 180°F |"
# Returns the stripped cells.
# Example: ["5", "What temperature range ...?", "impervia", "1", "-40°F to 180°F"]
def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


# Read an Evidence cell from an answer key into evidence groups.
#   cell:  groups separated by " ; ", each "source: term, term".
#          Example: "defender: single-hung, 17235, 17792 ; impervia: 39352"
# Returns (source alias, lower-case terms) groups.
# Example: [("defender", ["single-hung", "17235", "17792"]), ("impervia", ["39352"])]
def parse_evidence(cell: str) -> list[tuple[str, list[str]]]:
    groups = []
    for group in cell.split(" ; "):
        alias, _, terms = group.partition(":")
        groups.append((alias.strip(), [term.strip().lower() for term in terms.split(",")]))
    return groups


# Turn the cells of an answer-key row into a Question, or None if the row
# isn't a numbered question (headers, separators, prose).
#   cells:  output of table_cells.
#           Example: ["8", "Compare the solid frame colors ...", "defender + impervia",
#                     "2 (both)", "Defender: White, Bronze. ..."]
# Returns the Question. For the example, targets are defender p2 and impervia p2.
# Evidence comes from a sixth (Evidence) column when the key has one,
# otherwise from EVIDENCE.
def parse_question_row(cells: list[str]) -> Question | None:
    if len(cells) < 5 or not cells[0].isdigit():
        return None
    sources = [ALIASES[alias.strip()] for alias in cells[2].split("+")]
    pages = [int(page) for page in re.findall(r"\d+", cells[3])]
    targets = {(source, page) for source in sources for page in pages}
    question_id = int(cells[0])
    if len(cells) >= 6 and cells[5]:
        evidence = parse_evidence(cells[5])
    else:
        evidence = EVIDENCE.get(question_id, [])
    return Question(id=question_id, text=cells[1], targets=targets, evidence=evidence)


# Recognise a row of the "Negative case" table: a question the documents
# can't answer, which retrieval should flag rather than answer.
#   cells:  output of table_cells.
#           Example: ["What does a Defender Series window cost per square foot?",
#                     "Not in the documents. ..."]
# Returns the question text, or None if the row isn't a negative case.
def parse_negative_row(cells: list[str]) -> str | None:
    if len(cells) == 2 and cells[0].endswith("?") and "Question" not in cells[0]:
        return cells[0]
    return None


# Read the answer key, so the script scores against the same file a human
# reviewer reads rather than a copy that could drift from it.
#   path:  the markdown answer key.
#          Example: Path("/home/user/ai-backend-screen/SAMPLE_QUESTIONS.md")
# Returns (answerable questions, negative-case question texts).
def load_key(path: Path = KEY) -> tuple[list[Question], list[str]]:
    questions: list[Question] = []
    negatives: list[str] = []
    for line in path.read_text().splitlines():
        cells = table_cells(line)
        if question := parse_question_row(cells):
            questions.append(question)
        elif negative := parse_negative_row(cells):
            negatives.append(negative)
    return questions, negatives


# Cut a page's text into fixed-size, overlapping character windows: the
# chunking a default tutorial pipeline uses.
#   text:     the page's raw extracted text.
#   size:     window length in characters. Example: 800
#   overlap:  characters shared by consecutive windows. Example: 100
# Returns (window index, window text) pairs, skipping blank windows. Indexes
# count blank windows too, so they match the position on the page.
# Example: 1,500 characters with size 800 and overlap 100 gives windows
# starting at 0, 700 and 1400.
def text_windows(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    starts = range(0, max(len(text), 1), size - overlap)
    windows = [(index, text[start:start + size]) for index, start in enumerate(starts)]
    return [(index, window) for index, window in windows if window.strip()]


# Build the baseline corpus: raw page text in fixed-size windows, with no
# layout, table or footnote handling. Comparing against it shows what the
# structure-aware chunker in rag.py buys.
#   docs_dir:  folder of documents to chunk. Example: Path("docs")
#   size:      window length in characters. Example: 800
#   overlap:   characters shared by consecutive windows. Example: 100
# Returns embedded chunks with source and page metadata.
# Example id: "impervia-spec-sheet-pros::2::1" (page 2, second window).
def naive_chunks(docs_dir: Path, size: int = 800, overlap: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in rag.list_documents(docs_dir):
        with pdfplumber.open(path) as pdf:
            for page_no, page in enumerate(pdf.pages, 1):
                for index, window in text_windows(page.extract_text() or "", size, overlap):
                    chunks.append(Chunk(f"{path.stem}::{page_no}::{index}", window, [],
                                        {"source": path.name, "page": page_no}))
    for chunk, vector in zip(chunks, rag.embed_texts([chunk.text for chunk in chunks])):
        chunk.embedding = vector
    return chunks


# Read the command line.
# Returns the parsed arguments: k (results per question, example: 3),
# verbose (print the rank of every expected page), key (the answer key
# to score, example: Path("EXTRA_QUESTIONS.md")) and answers (score generated
# answers instead of retrieval).
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--key", type=Path, default=KEY,
                        help="answer key to score (default: SAMPLE_QUESTIONS.md)")
    parser.add_argument("--answers", action="store_true",
                        help="score answers generated with Claude (one API call per question)")
    return parser.parse_args()


# List the retrieval setups to compare, naive baseline first, so the table
# reads from simplest to most capable.
#   structured:  chunks from the structure-aware pipeline (the real index).
#   baseline:    chunks from naive_chunks.
# Returns the configurations in table order.
def build_configs(structured: list[Chunk], baseline: list[Chunk]) -> list[Config]:
    return [Config("naive+dense", "dense", False, baseline),
            Config("naive+rerank", "hybrid", True, baseline),
            Config("dense", "dense", False, structured),
            Config("hybrid", "hybrid", False, structured),
            Config("hybrid+rerank", "hybrid", True, structured)]


# Score one question's retrieved chunks against its expected targets.
#   question:  the question and its expected (source, page) targets.
#   hits:      the chunks retrieved for it, best first.
# Returns the QuestionScore.
def score_question(question: Question, hits: list[rag.Hit]) -> QuestionScore:
    retrieved = [(hit.chunk.metadata["source"], hit.chunk.metadata["page"]) for hit in hits]
    found = question.targets & set(retrieved)
    first_rank = next((rank for rank, target in enumerate(retrieved, 1)
                       if target in question.targets), None)
    ranks = {target: [rank for rank, got in enumerate(retrieved, 1) if got == target]
             for target in sorted(question.targets)}
    return QuestionScore(all_targets=found == question.targets,
                         any_target=bool(found),
                         reciprocal_rank=1 / first_rank if first_rank else 0.0,
                         has_evidence=evidence_found(question, hits),
                         target_ranks=ranks)


# Run every question through one configuration.
#   config:     the retrieval setup to test.
#   questions:  the answerable questions from the key.
#   k:          results to retrieve per question. Example: 3
# Returns one QuestionScore per question, in the same order.
def score_config(config: Config, questions: list[Question], k: int) -> list[QuestionScore]:
    return [score_question(question,
                           rag.search(question.text, config.corpus, k=k,
                                      mode=config.mode, rerank=config.rerank))
            for question in questions]


# Print the corpus sizes and the column headings of the results table.
#   structured_count:  number of chunks in the real index. Example: 69
#   baseline_count:    number of naive baseline chunks. Example: 25
#   question_count:    number of answerable questions. Example: 8
#   k:                 results retrieved per question. Example: 3
def print_table_header(structured_count: int, baseline_count: int,
                       question_count: int, k: int) -> None:
    print(f"{structured_count} structured chunks ({baseline_count} naive baseline chunks), "
          f"{question_count} questions, k={k}\n")
    header = (f"{'config':<15}{'all@k':>7}{'any@k':>7}{'MRR':>6}{'evid@k':>8}"
              f"   per-question evidence@k")
    print(header)
    print("-" * len(header))


# Print one configuration's averaged metrics and a pass/fail mark per question.
#   name:       the configuration's label. Example: "hybrid"
#   questions:  the questions, for their numbers.
#   scores:     the configuration's score on each question, in the same order.
# Example output: "hybrid  0.88  1.00  1.00  1.00   Q1✓ Q2✓ ..."
def print_config_row(name: str, questions: list[Question], scores: list[QuestionScore]) -> None:
    n = len(scores)
    all_rate = sum(s.all_targets for s in scores) / n
    any_rate = sum(s.any_target for s in scores) / n
    mrr = sum(s.reciprocal_rank for s in scores) / n
    evidence_rate = sum(s.has_evidence for s in scores) / n
    marks = " ".join(f"Q{q.id}{'✓' if s.has_evidence else '✗'}"
                     for q, s in zip(questions, scores))
    print(f"{name:<15}{all_rate:>7.2f}{any_rate:>7.2f}{mrr:>6.2f}{evidence_rate:>8.2f}"
          f"   {marks}")


# Print, for each question, the ranks at which each expected page was
# retrieved (verbose mode), to see near misses that the averages hide.
#   questions:  the questions, for their numbers.
#   scores:     one configuration's score on each question, in the same order.
# Example output: "  Q4: impervia p1 @ [1, 4], impervia p3 @ -"
def print_rank_details(questions: list[Question], scores: list[QuestionScore]) -> None:
    for question, score in zip(questions, scores):
        parts = [f"{source.split('-')[0]} p{page} @ {ranks or '-'}"
                 for (source, page), ranks in score.target_ranks.items()]
        print(f"  Q{question.id}: " + ", ".join(parts))


# Check the "not in the documents" signal: the reranker's best score for each
# question, against the threshold query.py uses to warn the user. Answerable
# questions should land above it and negative cases below.
#   chunks:     the structured index to search.
#   questions:  the answerable questions.
#   negatives:  question texts the documents can't answer.
#               Example: ["What does a Defender Series window cost per square foot?"]
def print_confidence_check(chunks: list[Chunk], questions: list[Question],
                           negatives: list[str]) -> None:
    print(f"\nConfidence check (top cross-encoder score; < {NO_ANSWER_THRESHOLD} => 'not in docs'):")
    answerable_scores, negative_scores = [], []
    for text in [question.text for question in questions] + negatives:
        top = rag.search(text, chunks, k=1, rerank=True)[0]
        verdict = "NO ANSWER" if top.rerank < NO_ANSWER_THRESHOLD else "answerable"
        tag = "NEG " if text in negatives else "    "
        print(f"  {tag}{top.rerank:7.2f}  {verdict:<10}  {text[:75]}")
        (negative_scores if text in negatives else answerable_scores).append(top.rerank)
    print_confidence_summary(answerable_scores, negative_scores)


# Summarise the confidence check: how often the threshold gets each kind of
# question right, and the score ranges, which show how much room the
# threshold has.
#   answerable_scores:  top rerank score of each answerable question. Example: [5.04, 7.83]
#   negative_scores:    top rerank score of each unanswerable question. Example: [-1.37]
# Example output:
#   "Answerable scored >= 0.0: 20/20 (range 1.20 to 8.10)"
#   "Not answerable scored < 0.0: 17/20 (range -9.80 to 2.30)"
def print_confidence_summary(answerable_scores: list[float], negative_scores: list[float]) -> None:
    passed = sum(score >= NO_ANSWER_THRESHOLD for score in answerable_scores)
    flagged = sum(score < NO_ANSWER_THRESHOLD for score in negative_scores)
    print(f"\n  Answerable scored >= {NO_ANSWER_THRESHOLD}: {passed}/{len(answerable_scores)} "
          f"(range {min(answerable_scores):.2f} to {max(answerable_scores):.2f})")
    print(f"  Not answerable scored < {NO_ANSWER_THRESHOLD}: {flagged}/{len(negative_scores)} "
          f"(range {min(negative_scores):.2f} to {max(negative_scores):.2f})")


# Generate an answer for one question from its top-k reranked chunks, the
# retrieval setup that scores best.
#   text:    the question. Example: "What is the R-value of the Impervia foam-insulated frame?"
#   chunks:  the structured index.
#   k:       chunks to give the model. Example: 5
# Returns the AnswerResult.
def answer_question(text: str, chunks: list[Chunk], k: int) -> AnswerResult:
    hits = rag.search(text, chunks, k=k, mode="hybrid", rerank=True)
    return generate_or_exit(text, hits)


# Print one generated answer's outcome on a line: whether it answered,
# whether an answerable question's citations hold the evidence, and the
# start of the answer text.
#   tag:      "ANS" for an answerable question, "NEG" for an unanswerable one.
#   result:   the generated answer.
#   cites_evidence:  for answerable questions, whether a cited chunk holds the
#                    evidence; None for unanswerable ones.
# Example output: "  ANS  answered   evidence ✓  Q: What colors are ... -> White, Slate Gray ..."
def print_answer_line(tag: str, result: AnswerResult, cites_evidence: bool | None) -> None:
    verdict = "answered " if result.answerable else "abstained"
    evidence = "" if cites_evidence is None else f"evidence {'✓' if cites_evidence else '✗'}"
    print(f"  {tag}  {verdict}  {evidence:<10}  Q: {result.question[:60]} -> {result.answer[:70]}")


# Score generated answers: answerable questions should be answered with
# citations that hold the evidence, unanswerable ones should be declined.
# This calls the Claude API once per question.
#   chunks:     the structured index.
#   questions:  the answerable questions.
#   negatives:  question texts the documents can't answer.
#   k:          chunks given to the model per question. Example: 5
def print_answer_check(chunks: list[Chunk], questions: list[Question], negatives: list[str],
                       k: int) -> None:
    print(f"Generated answers (hybrid + rerank, top {k} chunks per question):")
    answered = cited = abstained = 0
    for question in questions:
        result = answer_question(question.text, chunks, k)
        has_evidence = result.answerable and evidence_found(question, result.citations)
        answered += result.answerable
        cited += has_evidence
        print_answer_line("ANS", result, has_evidence)
    for text in negatives:
        result = answer_question(text, chunks, k)
        abstained += not result.answerable
        print_answer_line("NEG", result, None)
    print(f"\n  Answerable questions answered: {answered}/{len(questions)}")
    print(f"  ...with a cited chunk holding the evidence: {cited}/{len(questions)}")
    print(f"  Unanswerable questions declined: {abstained}/{len(negatives)}")


# Entry point: load the index, the answer key and the baseline, score every
# configuration, then check the "not in the documents" signal. With
# --answers, score generated answers instead.
def main() -> None:
    args = parse_args()
    if args.answers:
        questions, negatives = load_key(args.key)
        print_answer_check(ingest(DEFAULT_DOCS_DIR, DEFAULT_INDEX), questions, negatives, args.k)
        return
    structured = ingest(DEFAULT_DOCS_DIR, DEFAULT_INDEX)
    questions, negatives = load_key(args.key)
    baseline = naive_chunks(DEFAULT_DOCS_DIR)

    print_table_header(len(structured), len(baseline), len(questions), args.k)
    for config in build_configs(structured, baseline):
        scores = score_config(config, questions, args.k)
        print_config_row(config.name, questions, scores)
        if args.verbose:
            print_rank_details(questions, scores)

    if negatives:
        print_confidence_check(structured, questions, negatives)


if __name__ == "__main__":
    main()
