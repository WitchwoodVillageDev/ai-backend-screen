"""Tests for answer.py's handling of model replies, and query.py's input check.

These use a stand-in client that returns prepared replies, so they check how
replies are handled (citations, abstention, refusals, retries) without calling
the Claude API. They don't test the model's judgement; `python evaluate.py
--answers` does that against the real API.

    python -m pytest test_answer.py -q
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pydantic

import answer
import query
import rag
from answer import GroundedAnswer, generate_answer, resolve_citations
from screen import Chunk


# Build a retrieved hit for the tests.
#   number:  makes the id and text unique. Example: 2
#   source:  the chunk's file name. Example: "impervia-spec-sheet-pros.pdf"
#   page:    the chunk's page. Example: 2
# Returns a Hit whose text names the number. Example text: "chunk 2 text"
def make_hit(number: int, source: str = "impervia-spec-sheet-pros.pdf", page: int = 2) -> rag.Hit:
    chunk = Chunk(id=f"doc::{number:03d}", text=f"Header (page {page})\nchunk {number} text",
                  embedding=[], metadata={"source": source, "page": page,
                                          "section": "Product Specifications",
                                          "doc_title": "Pella Impervia"})
    return rag.Hit(chunk, score=1.0, dense=0.5, lexical=1.0)


# Build a reply as client.beta.messages.parse returns it.
#   stop_reason:  why the model stopped. Example: "end_turn"
#   parsed:       the structured output, or None.
#   category:     refusal category, for stop_reason "refusal". Example: "cyber"
# Returns an object with the fields answer.py reads.
def make_reply(stop_reason: str, parsed: GroundedAnswer | None = None,
               category: str | None = None) -> SimpleNamespace:
    details = SimpleNamespace(category=category) if category else None
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed,
                           model="claude-opus-5-6", stop_details=details)


# A stand-in for anthropic.Anthropic that returns prepared replies in order
# and records each request, so tests can check what was sent.
#   replies:  what each call returns; an Exception instance is raised instead.
class FakeClient:

    # Store the replies and set up the client.beta.messages.parse path.
    #   replies:  replies or exceptions, one per expected call.
    def __init__(self, replies: list):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse))

    # Record the request and return (or raise) the next prepared reply.
    #   kwargs:  the request parameters answer.py sends.
    # Returns the next reply.
    def parse(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


# An answerable reply keeps its text, and its citations map to the cited hits,
# without repeats or out-of-range numbers.
def test_answer_with_citations():
    hits = [make_hit(1), make_hit(2), make_hit(3)]
    client = FakeClient([make_reply("end_turn", GroundedAnswer(
        answerable=True, answer="The FL number is 39352.", cited_sources=[2, 2, 9]))])
    result = generate_answer("What is the FL number?", hits, client=client)
    assert result.answerable
    assert result.answer == "The FL number is 39352."
    assert [hit.chunk.id for hit in result.citations] == ["doc::002"]
    assert result.stop_reason == "end_turn"


# An abstention comes back as not answerable, with no citations even if the
# model listed some.
def test_abstention():
    client = FakeClient([make_reply("end_turn", GroundedAnswer(
        answerable=False, answer="The documents give no R-value.", cited_sources=[1]))])
    result = generate_answer("What is the R-value?", [make_hit(1)], client=client)
    assert not result.answerable
    assert result.citations == []
    assert "R-value" in result.answer


# A refusal counts as no answer, and the message names its category.
def test_refusal_is_not_an_answer():
    client = FakeClient([make_reply("refusal", category="cyber")])
    result = generate_answer("Question?", [make_hit(1)], client=client)
    assert not result.answerable
    assert result.stop_reason == "refusal"
    assert "cyber" in result.answer


# A reply that failed the schema is resent once, and the second reply is used.
def test_schema_failure_is_retried():
    client = FakeClient([
        make_reply("schema_enforcement_failed"),
        make_reply("end_turn", GroundedAnswer(answerable=True, answer="72\"", cited_sources=[1])),
    ])
    result = generate_answer("Max height?", [make_hit(1)], client=client)
    assert result.answerable
    assert len(client.requests) == 2


# JSON the SDK can't validate is treated like a schema failure: retried, and
# after the retry runs out, reported as no answer.
def test_invalid_json_gives_up_after_retry():
    error = pydantic.ValidationError.from_exception_data("GroundedAnswer", [])
    client = FakeClient([error, error])
    result = generate_answer("Question?", [make_hit(1)], client=client)
    assert not result.answerable
    assert result.stop_reason == "schema_enforcement_failed"
    assert len(client.requests) == 2


# A finished reply with no structured output (an empty reply) is no answer.
def test_empty_reply_is_not_an_answer():
    client = FakeClient([make_reply("end_turn", None)])
    result = generate_answer("Question?", [make_hit(1)], client=client)
    assert not result.answerable


# With nothing retrieved, no request is sent.
def test_no_hits_skips_the_api():
    client = FakeClient([])
    result = generate_answer("Question?", [], client=client)
    assert not result.answerable
    assert client.requests == []


# The request uses the configured model, structured output, the refusal
# fallback, and a prompt with numbered sources followed by the question.
def test_request_contents():
    hits = [make_hit(1, page=2), make_hit(2, source="defender-series-vinyl-windows-spec-sheet.pdf",
                                          page=1)]
    client = FakeClient([make_reply("end_turn", GroundedAnswer(
        answerable=True, answer="Yes.", cited_sources=[1]))])
    generate_answer("Which colors?", hits, client=client)
    request = client.requests[0]
    assert request["model"] == answer.ANSWER_MODEL
    assert request["output_format"] is GroundedAnswer
    assert request["fallbacks"] == "default"
    assert answer.FALLBACK_BETA in request["betas"]
    prompt = request["messages"][0]["content"]
    assert '<source number="1"' in prompt and '<source number="2"' in prompt
    assert 'file="defender-series-vinyl-windows-spec-sheet.pdf" page="1"' in prompt
    assert prompt.rstrip().endswith("Question: Which colors?")


# Citation numbers are 1-based positions in the retrieved list.
def test_resolve_citations():
    hits = [make_hit(1), make_hit(2)]
    assert [h.chunk.id for h in resolve_citations([2, 1], hits)] == ["doc::002", "doc::001"]
    assert resolve_citations([0, 3, -1], hits) == []


# query.py's JSON output includes the answer and its cited chunks.
def test_query_json_includes_answer():
    hits = [make_hit(1)]
    result = answer.AnswerResult("Q?", True, "Yes.", hits, "end_turn", "claude-opus-5-6")
    data = json.loads(query.hits_to_json("Q?", hits, result))
    assert data["answer"]["answerable"] is True
    assert data["answer"]["citations"][0]["id"] == "doc::001"
    assert json.loads(query.hits_to_json("Q?", hits))["answer"] is None


# Blank input and template placeholders are rejected; real questions pass,
# including short ones and ones with angle brackets inside a sentence.
def test_question_problem():
    assert query.question_problem("") is not None
    assert query.question_problem("   ") is not None
    assert "placeholder" in query.question_problem("<question>")
    assert "placeholder" in query.question_problem("  <your question here> ")
    assert query.question_problem("??? 123") is not None
    assert query.question_problem("What is the FL # for the patio door?") is None
    assert query.question_problem("Is U-Factor <0.30 available?") is None
    assert query.question_problem("Colors?") is None


# A rejected question is never searched, so it costs no retrieval or API call.
def test_rejected_question_is_not_searched(monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise AssertionError("retrieve should not be called")
    monkeypatch.setattr(query, "retrieve", fail)
    args = SimpleNamespace(answer=True, json=False, width=80)
    assert query.answer("<question>", [], args) is False
    assert "placeholder" in capsys.readouterr().err


# The model is told to decline a missing or placeholder question rather than
# pick a topic from the sources; the live model's behaviour isn't tested here.
def test_prompt_covers_missing_questions():
    assert "placeholder" in answer.SYSTEM_PROMPT
    assert "Never pick a topic from the sources" in answer.SYSTEM_PROMPT
