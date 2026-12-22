"""Grounded answer generation: turn retrieved chunks into a cited answer, or abstain.

Retrieval finds chunks that are *about* a question; it can't tell whether they
*contain the answer* (see NOTES.md, Extra test set). This module asks Claude
to answer only from the retrieved chunks, cite the ones it used, and say so
when they don't hold the answer.

    python query.py --answer --rerank "What is the FL approval number for the Impervia sliding patio door?"

Needs Anthropic API credentials: ``ant auth login``, or set ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import anthropic
import pydantic
from pydantic import BaseModel

import rag

# Model that writes answers. Claude Opus 5.6 requires 30-day data retention;
# an organization with zero data retention should use "claude-opus-5-5".
ANSWER_MODEL = "claude-opus-5-6"

# Thinking depth. Answering from a handful of short chunks is a light task;
# "medium" is this model's default, set explicitly so it's visible.
ANSWER_EFFORT = "medium"

# Output token ceiling. Answers are a few sentences; this leaves room for thinking.
ANSWER_MAX_TOKENS = 16000

# Beta that lets a request declined by a safety classifier be retried on
# another model server-side, instead of coming back as a refusal.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# How many times to resend after a reply that never matched the output schema.
# The API documents that resending can succeed.
SCHEMA_RETRIES = 1

# Instructions for the model. Kept constant so every request starts the same way.
SYSTEM_PROMPT = """\
You answer questions about product documents (window and door spec sheets) using only the \
numbered sources you are given. The sources are excerpts retrieved by a search system, so \
they may be related to the question without containing its answer.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge, and do not estimate, \
infer from typical products, or fill gaps.
- If the sources do not contain the answer, set answerable to false and use the answer field \
to say briefly what information is missing. Do not give a partial answer from general knowledge.
- If the sources answer only part of the question, set answerable to true, answer that part, \
and say which part the documents don't cover.
- Quote figures, units, model names and approval numbers exactly as the sources write them.
- A source's "Footnotes:" line belongs to that source and can be cited with it.
- List the number of every source your answer relies on in cited_sources; list none when \
answerable is false.
- Keep the answer to one to three sentences.
- If the question is missing, empty, a template placeholder (such as "<question>"), or not a \
question about these products, set answerable to false, list no sources, and ask the user \
to rephrase. Never pick a topic from the sources to answer instead."""


# The structured reply the model must return.
#   answerable:      True if the sources contain the answer (or part of it).
#   answer:          the answer, or, when answerable is False, what's missing.
#                    Example: "The FL approval number is 39352 for one-, two- and three-panel doors."
#   cited_sources:   numbers of the sources the answer relies on. Example: [1, 3]
class GroundedAnswer(BaseModel):
    answerable: bool
    answer: str
    cited_sources: list[int]


# The outcome of answering one question, ready to print or score.
#   question:     the question asked.
#   answerable:   False when the model abstained, declined, or gave no usable reply.
#   answer:       the answer text, or the reason there is none.
#   citations:    the retrieved hits the answer cites, in the order cited.
#   stop_reason:  why the model stopped. Example: "end_turn", "refusal"
#   model:        the model that wrote the reply; differs from ANSWER_MODEL
#                 when a server-side fallback answered. Example: "claude-opus-5-6"
@dataclass
class AnswerResult:
    question: str
    answerable: bool
    answer: str
    citations: list[rag.Hit] = field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None


# The client, created on first use so that importing this module (as
# query.py does) never needs credentials unless an answer is requested.
_CLIENT: dict[str, anthropic.Anthropic] = {}


# Get the shared Anthropic client. It resolves credentials from the
# environment: ANTHROPIC_API_KEY, or an `ant auth login` profile.
# Returns the client.
def _client() -> anthropic.Anthropic:
    if "client" not in _CLIENT:
        _CLIENT["client"] = anthropic.Anthropic()
    return _CLIENT["client"]


# Format one retrieved chunk as a numbered source, with its document, page
# and section as attributes so the model can tell the two products apart.
#   number:  the source's number, from 1. Example: 2
#   hit:     the retrieved chunk.
# Returns the tagged source.
# Example: '<source number="2" document="Pella Impervia" file="impervia-spec-sheet-pros.pdf"
#           page="2" section="Product Specifications">\nPella Impervia > ...\n</source>'
def format_source(number: int, hit: rag.Hit) -> str:
    meta = hit.chunk.metadata
    attributes = (f'number="{number}" document="{meta.get("doc_title", "")}" '
                  f'file="{meta.get("source", "")}" page="{meta.get("page", "")}" '
                  f'section="{meta.get("section", "")}"')
    return f"<source {attributes}>\n{hit.chunk.text}\n</source>"


# Build the user message: the numbered sources first, then the question.
#   question:  the question. Example: "What colors are the Impervia blinds available in?"
#   hits:      the retrieved chunks, best first; numbered from 1 in this order.
# Returns the message text.
def build_prompt(question: str, hits: list[rag.Hit]) -> str:
    sources = "\n\n".join(format_source(number, hit) for number, hit in enumerate(hits, 1))
    return f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}"


# Send one answer request with structured output, so the reply always has
# the answerable / answer / cited_sources fields. The "default" fallback lets a
# classifier decline be retried on Anthropic's recommended model.
#   client:  the Anthropic client.
#   prompt:  the user message from build_prompt.
# Returns the parsed message.
def _request(client: anthropic.Anthropic, prompt: str):
    return client.beta.messages.parse(
        model=ANSWER_MODEL,
        max_tokens=ANSWER_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        output_format=GroundedAnswer,
        output_config={"effort": ANSWER_EFFORT},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )


# Send the request, resending up to SCHEMA_RETRIES times when the reply never
# matched the schema (stop reason "schema_enforcement_failed", or JSON the SDK
# can't validate).
#   client:  the Anthropic client.
#   prompt:  the user message from build_prompt.
# Returns (the parsed message or None, the last stop reason).
# Example: (<message>, "end_turn") or (None, "schema_enforcement_failed")
def _request_with_retry(client: anthropic.Anthropic, prompt: str):
    stop_reason = None
    for _ in range(SCHEMA_RETRIES + 1):
        try:
            response = _request(client, prompt)
        except (pydantic.ValidationError, json.JSONDecodeError):
            stop_reason = "schema_enforcement_failed"
            continue
        if response.stop_reason != "schema_enforcement_failed":
            return response, response.stop_reason
        stop_reason = response.stop_reason
    return None, stop_reason


# Map the model's cited source numbers back to retrieved hits, dropping any
# number outside the list rather than trusting it.
#   numbers:  cited source numbers. Example: [2, 2, 9]
#   hits:     the retrieved chunks the sources were numbered from.
# Returns the cited hits, without repeats, in the order cited.
# Example: with 5 hits, [2, 2, 9] -> [hits[1]]
def resolve_citations(numbers: list[int], hits: list[rag.Hit]) -> list[rag.Hit]:
    valid = [n for n in dict.fromkeys(numbers) if 1 <= n <= len(hits)]
    return [hits[n - 1] for n in valid]


# Explain why a reply can't be used, for each stop reason other than a
# normal finish.
#   stop_reason:  the stop reason. Example: "refusal"
#   response:     the message, for its refusal details; None if there was none.
# Returns the explanation shown in place of an answer.
# Example: "The model declined to answer (category: cyber)."
def _failure_message(stop_reason: str | None, response) -> str:
    if stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        return f"The model declined to answer (category: {category})."
    if stop_reason == "schema_enforcement_failed":
        return "The model's reply didn't match the expected format, even after a retry."
    if stop_reason == "max_tokens":
        return "The model ran out of output tokens before finishing."
    return f"No usable reply (stop reason: {stop_reason})."


# Answer a question from retrieved chunks, or abstain when they don't contain
# the answer. A declined or malformed reply counts as no answer, so callers
# never show unverified text.
#   question:  the question. Example: "What is the R-value of the Impervia foam-insulated frame?"
#   hits:      the retrieved chunks, best first. Example: rag.search(question, chunks, k=5, rerank=True)
#   client:    an Anthropic client; None uses the shared one (tests pass a stand-in).
# Returns the AnswerResult. For the example question: answerable False, with
# an answer saying the documents give no R-value.
def generate_answer(question: str, hits: list[rag.Hit],
                    client: anthropic.Anthropic | None = None) -> AnswerResult:
    if not hits:
        return AnswerResult(question, False, "No documents were retrieved for this question.")
    response, stop_reason = _request_with_retry(client or _client(), build_prompt(question, hits))
    model = getattr(response, "model", None)
    if response is None or stop_reason != "end_turn" or response.parsed_output is None:
        return AnswerResult(question, False, _failure_message(stop_reason, response),
                            stop_reason=stop_reason, model=model)
    parsed = response.parsed_output
    citations = resolve_citations(parsed.cited_sources, hits) if parsed.answerable else []
    return AnswerResult(question, parsed.answerable, parsed.answer, citations,
                        stop_reason=stop_reason, model=model)
