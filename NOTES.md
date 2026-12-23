# NOTES

## Running it

```bash
pip install -r requirements.txt
python ingest.py --show                     # parse, chunk, embed -> .index/index.json, print the store
python ingest.py --dump CHUNKS.txt          # write every chunk's full text (committed as CHUNKS.txt)
python query.py "What is the FL approval number for the Impervia sliding patio door?"
python query.py --rerank -k 3 "What does a Defender Series window cost per square foot?"
python query.py                             # interactive
python evaluate.py -k 3 -v                  # score against SAMPLE_QUESTIONS.md
python evaluate.py --key EXTRA_QUESTIONS.md -k 3   # 20 more answerable + 20 unanswerable questions
python -m pytest test_answer.py -q          # answer handling, no API calls
```

Grounded answers with Claude (optional; needs Anthropic API credentials):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python query.py --answer --rerank "What is the FL approval number for the Impervia sliding patio door?"
python evaluate.py --answers --key EXTRA_QUESTIONS.md   # one API call per question (40)
```

pgvector (optional): `docker compose up -d --wait`, then `python ingest.py --store postgres`
and `python query.py --store postgres [--rerank] "..."`. `python screen.py [--store postgres]`
still works. Its TODO functions now call the same pipeline.

Retrieval uses two small models that run on your own computer, so documents and questions
never leave it (only `--answer` sends the retrieved chunks to the Claude API). The fastembed
library downloads each one from Hugging Face the first time it's needed:

| Model | Job | Download |
|---|---|---|
| `BAAI/bge-small-en-v1.5`, as the quantized copy `Qdrant/bge-small-en-v1.5-onnx-Q` | Embeddings: turns each chunk and question into 384 numbers that represent its meaning | ~67 MB |
| `Xenova/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker, used only with `--rerank` and by `evaluate.py` | ~80–92 MB |

* **CPU only, no PyTorch.** Both are ONNX files run by `onnxruntime`, so no graphics card is
  needed and the multi-gigabyte PyTorch install is avoided. *Quantized* means the model's
  numbers are stored at lower precision: a smaller, faster file at a very small cost in
  accuracy.
* **No account or API key** is needed for retrieval.
* **Where the downloads go.** fastembed keeps them in the system's temporary folder
  (`/tmp/fastembed_cache` on Linux, under `%TEMP%` on Windows). If that folder is cleared,
  the next run downloads them again.
* **Timing, measured on a cloud Linux machine (yours will differ).** Building the index
  takes about 11–14 s, mostly loading the embedding model. A query takes about 1 s; the
  first `--rerank` in a process adds about 8 s to load the reranker. In interactive mode
  (`python query.py` with no question) the models stay loaded, so later questions take
  about 0.5 s even with reranking.

| File | Role |
|---|---|
| `rag.py` | Pipeline: layout-aware PDF parsing, chunking, embedding, index persistence, hybrid search, rerank |
| `ingest.py` | CLI: build or refresh the index (file, optionally also pgvector) |
| `query.py` | CLI: top-k chunks with source, page, section and scores; low-confidence warning; `--answer` |
| `answer.py` | Grounded answer generation with Claude: cited answer, or abstain |
| `evaluate.py` | Scores retrieval against an answer key, compared with a naive baseline; `--answers` scores generated answers |
| `test_answer.py` | Tests for answer handling, using a stand-in client (no API calls) |

## What the documents look like (and why that drives everything)

These are two marketing spec sheets, not prose. Plain `extract_text()` breaks them in four ways:

* **Multi-column layout.** Reading left to right across the page interleaves columns. On
  Impervia p.2, every spec-table row comes out glued to a line of the hardware text beside it.
* **Tables.** Their headers span two lines and aren't ruled, so a row like
  `Double-Hung 17.875" 28.75" 53.125" ...` means nothing without its column names.
* **Footnotes.** They're printed in 3–5 pt type, sometimes on a different page from the claim
  (Impervia's are all on p.3). They're tied to the claim only by a superscript ("73x more
  impact resistant²").
* **Captions and callouts.** Swatch labels ("White", "Bronze") and big-type callouts ("73x")
  are separate floating text boxes.

## Parsing

PyMuPDF provides positioned text blocks with font sizes and a superscript flag. pdfplumber
provides table cells: PyMuPDF split `17.875"` across two cells in the Defender table, and
pdfplumber did not.

1. **Footnote markers.** Superscript digit spans become `[n]` markers and are recorded as
   references. This stops `Screens⁴` from fusing into "Screens4". Table cells get the same
   treatment by character size, so `37-1/2"⁸` becomes `37-1/2"[8]`.
2. **Block classification** uses font size relative to the page's dominant body size:
   * *footnote*: ≤ 5.5 pt and starting with its number.
   * *heading*: ≥ 1.25× body size and short.
   * *body*: everything else.

   A "heading" with nothing under it is demoted to body text. That's how the large
   "73x / 7.8x / 19x" callouts on Impervia p.2 stay in the index instead of disappearing.
3. **Columns.** Gutters are vertical strips that no block crosses. Gutters that would create a
   column narrower than 15% of the page are ignored, because those separate a row label from
   its value, not two columns.
4. **Sections.** Each body block belongs to the nearest heading above it *in the same column*.
   Blocks inside a section are read in visual rows, so a label like "InsulShield Low-E Glass"
   stays next to its value.
5. **Tables.** Table text is removed from the body flow. Headers are rebuilt from the words
   just above the table, assigned to columns by x-position. Characters are assigned to cells
   by their centre point; otherwise the "." of `.13-.61` is lost when it straddles a cell border.

Boilerplate pointers ("1, 2 See back cover for disclosures.") are dropped. The real
footnote text is indexed.

## Chunking: the rationale

The aim is for one chunk to be one self-contained fact: something a reader, or an LLM, can
use without seeing the page. There are three chunk types:

| Type | Unit | Why |
|---|---|---|
| `table_row` | One row, written as `Header: value \| Header: value ...` | A row is the natural answer unit (Q2, Q7). Repeating the headers in every row means a chunk boundary can never separate "Double-Hung" from `53.125"`, and the column names make the numbers retrievable by meaning ("maximum width"). A `table_summary` chunk per table lists all the rows for "which styles are available" questions. |
| `footnote` | One footnote, on the page where it's printed | The answer key expects the footnote's own page (Q3 → Defender p.1, Q4 → Impervia p.3). A short, single-topic chunk also embeds sharply. |
| `text` | A section's text in reading order, packed greedily from bullet items up to ~900 characters | Each bullet is one claim with a bold lead-in, so bullets are kept whole. Sentence splitting is the fallback only when a single unit is too long. |

Two additions make chunks self-describing:

* **Context header.** Every chunk starts with `"<doc title> > <section> (page N)"`, e.g.
  `Pella Impervia > Color & Finishes (page 2)`. Spec sheets repeat generic phrases
  ("Color-Matched Finishes: White ..." appears five times). Without the product name and
  section, those chunks can't be told apart, and Q8 ("Defender *vs* Impervia colours")
  needs the product name in the embedding.
* **Footnote resolution.** When a chunk cites `[n]`, the footnote text is appended to it:
  `Footnotes: [2] Impact testing ... ASTM D256, Method C`. The evidence then travels with
  the claim, even when the footnote is printed two pages later. The footnote also stays
  indexed on its own page, so both "where is the claim" and "where is the disclosure" work.

**No overlap.** Overlap is a hedge against cutting through a sentence at an arbitrary
position. Here the boundaries are structural (row, bullet, footnote, section), and the
context header supplies what overlap would otherwise carry. Overlap would mostly mean
duplicate near-identical hits in the top-k.

**Size.** Section text is capped at 900 characters (~200 tokens; a token is a word piece,
about 4–5 characters here). Footnote appendices can take a chunk to about 1,300 characters
(~300 tokens), still well under the 512 tokens the embedding model reads; it ignores
anything beyond that. The median chunk is ~280 characters, two or three sentences.

**Small chunks suit specific questions; broad questions need a larger k.** *k* is the
number of chunks a search returns (`query.py -k`, default 5; `--answer` gives the model
the top 5).

* **Specific questions are answered by one small chunk.** "What is the maximum width of a
  Defender Series double-hung window?" is answered by a single table row, which ranks first.
  A small chunk about one thing also gets a clear embedding; a large chunk mixing several
  topics gets a blurred average that matches none of them well. Most of the test questions
  are specific, which is why k=3 is enough for them.
* **Broad questions are answered by several chunks.** "What hardware options does Impervia
  offer?" is spread across three chunks: casement and awning hardware (p.2), the cam-action
  lock (p.2) and patio door hardware (p.3). With `--rerank`, the top 3 contains only the
  patio door chunk; the top 8 adds casement and awning hardware at #6 but still misses the
  cam-action lock, whose section ("Sliding, Single & Double-Hung") never says "hardware"
  and so doesn't reach the 20 candidates the reranker scores. A broad question needs a
  larger k, and even then can miss parts, so its answer can be incomplete.
* **The trade-off.** Larger chunks would cover broad questions in fewer results but make
  specific facts harder to find. These spec sheets are mostly asked about specific facts,
  so small chunks win here. For broad questions, the fixes are a larger k, more reranker
  candidates, or the per-product retrieval and metadata filters under "What I'd improve next".

## Retrieval

* **Dense.** Cosine similarity on normalised bge embeddings, with BGE's query instruction
  prefix on the query only (fastembed doesn't add it).
* **Hybrid (default).** Dense plus a small in-house BM25, fused with reciprocal-rank fusion.
  BM25 catches exact tokens that a 384-d model blurs: FL numbers, "ASTM D256",
  "double-hung". RRF combines rankings rather than scores, so nothing needs calibrating.
* **`--rerank`.** A cross-encoder re-scores the top 20 hybrid candidates, reading question and
  chunk together. It's the most precise mode, and it gives a score that can be thresholded:
  if the best chunk scores below 0, `query.py` prints a warning that the documents probably
  don't contain the answer. On the sample set, answerable questions score 4.8–8.3 and the
  "price per square foot" negative scores −1.4. On the larger extra test set the warning
  proved unreliable: it caught only 12 of 20 unanswerable questions (see
  [Extra test set](#extra-test-set-extra_questionsmd)). LLM answer generation fixes that
  (see [Answer generation](#answer-generation---answer)).

## Answer generation (`--answer`)

The cross-encoder threshold can't tell an on-topic question with a missing answer from an
answerable one (see [Extra test set](#extra-test-set-extra_questionsmd)), so `answer.py`
hands the retrieved chunks to an LLM that reads them and decides:

* **Model:** Claude Opus 5.6 (`claude-opus-5-6`) at effort `medium`. It requires 30-day data
  retention; an organization on zero data retention should set `ANSWER_MODEL` to
  `claude-opus-5-5`.
* **Input:** the top-k chunks as numbered `<source>` blocks, each tagged with its document,
  file, page and section, then the question.
* **Instructions:** use only facts in the sources; quote figures exactly; if the sources
  don't contain the answer, say so and name what's missing rather than answer from general
  knowledge; answer the covered part of a partly covered question and say what isn't covered.
* **Structured output:** the reply must match `{answerable, answer, cited_sources}`, so
  abstention is a field, not a phrase to detect. Citation numbers are mapped back to the
  retrieved chunks, and numbers outside the list are dropped.
* **Unusable input:** `query.py` rejects blank input and template placeholders such as
  `<question>` before any search or API call. Search always returns *something*, and in
  testing the model, given the literal `<question>`, picked a topic from the returned chunks
  and answered it. The instructions now also tell the model to decline a missing or
  meaningless question.
* **Failure handling:** a reply that fails the schema is resent once. A safety-classifier
  decline is retried server-side on Anthropic's recommended fallback model
  (`fallbacks: "default"`). Anything that still isn't a clean answer (refusal, malformed
  reply, `max_tokens`) is reported as no answer, never shown as one.

`python evaluate.py --answers` measures it: answerable questions answered, answers whose
cited chunks hold the evidence (the answer key's evidence terms), and unanswerable questions declined.

**Results** (`python evaluate.py --answers [--key EXTRA_QUESTIONS.md]`, top 5 hybrid +
rerank chunks per question):

| | Sample key | Extra test set | Both | Reranker threshold alone (both) |
|---|---|---|---|---|
| Answerable questions answered | 8 / 8 | 20 / 20 | **28 / 28** | 28 / 28 |
| ...citing a chunk that holds the evidence | 8 / 8 | 20 / 20 | **28 / 28** | n/a |
| Unanswerable questions declined | 1 / 1 | 20 / 20 | **21 / 21** | 13 / 21 |

On the sample key's harder cases, Q3's answer quotes the screen warning from footnote 4,
and Q4 (the 73x figure and its test method) and Q8 (both products' colours) cite chunks
holding all the evidence, from both documents for Q8. The evidence check reads citations,
not answer text, so whether every answer states every fact still needs a human read.

Every one of the eight on-topic questions the threshold let through is declined, with the
reason stated. For example, for "What is the R-value of the Impervia foam-insulated frame?"
the model replied that the sources say only that an optional foam-insulated frame and sash
are available, with no R-value. No answerable question was wrongly declined.

The extra set is 40 questions I wrote myself, and each key was run twice, so these results
show the approach works on this corpus rather than giving a precise error rate. Both keys
were run again after the rule about missing or placeholder questions was added to the
model's instructions, with the same results. Reply handling is also covered without
API calls by `test_answer.py` (answers, abstentions, refusals, retries, bad citation numbers).

## Storage

The default store is in memory plus a JSON file (`.index/index.json`) holding the text,
metadata and vectors. The file carries a fingerprint: a hash of the document bytes, the
model, the chunk size, `INDEX_VERSION` and the installed versions of PyMuPDF, pdfplumber,
pdfminer.six and fastembed. `query.py` reuses the index when the fingerprint
matches and otherwise re-ingests in-process. Separate processes share the work, and the
index can't silently go stale.

Those library versions are pinned in `requirements.txt`. An unpinned PyMuPDF on another
machine grouped Impervia page 2's text into blocks differently: the "Delivering unmatched
strength…" heading wasn't recognised, so that chunk lost its section name, and the
"73x / 7.8x / 19x" callouts came out in a different order. The words were the same and the
evaluation results didn't change, but chunk ids and `CHUNKS.txt` did. For 69 vectors, brute-force cosine search in Python takes
microseconds. A database would be overkill for this corpus, but the code path exists:

`--store postgres` upserts into pgvector, deletes rows whose ids no longer exist (stale
chunks after a document edit), adds an HNSW cosine index, and searches with `<=>`. Chunk ids
are `<doc>::<index>::<content-hash>`, so re-ingesting is idempotent. A changed chunk gets a
new id and the old row is removed.

## Results (`python evaluate.py -k 3`)

The strictest view: only 3 results per question.

| config | all@3 | any@3 | MRR | evidence@3 |
|---|---|---|---|---|
| naive: raw page text, 800/100 char windows, dense | 0.75 | 0.88 | 0.81 | 0.75 |
| naive + rerank | 0.88 | 1.00 | 0.92 | 0.75 |
| **structured, dense** | 0.75 | 1.00 | 1.00 | 0.88 |
| **structured, hybrid** | 0.88 | 1.00 | 1.00 | **1.00** |
| **structured, hybrid + rerank** | **1.00** | **1.00** | **1.00** | **1.00** |

* **all@3**: every expected (source, page) appears, e.g. both Q4 pages and both Q8 documents.
* **evidence@3**: the answer's evidence appears *intact in a single chunk*, e.g.
  "double" + `53.125` together, or "ASTM D256" + "10 samples" together. This is the metric
  that matters if an LLM writes the answer. Page-level hit rate flatters the naive baseline
  because these files have only 2–3 pages.
* At k=5 every structured configuration scores 1.00 on all metrics. The naive baseline
  scores 0.75 evidence@5 with dense retrieval.

**What each layer fixed.**

* **Structured chunking (Q2).** Naive chunking loses Q2 because the Double-Hung row sits
  inside a chunk dominated by interleaved glass-type text from the next column.
* **Footnote resolution (Q4).** Q4 has evidence at k=3 even with dense alone, although the
  p.3 footnote chunk isn't retrieved. The p.1 "73x" chunk carries its resolved footnote
  ("ASTM D256, Method C, 10 samples").
* **BM25 (Q8).** Dense misses Q8: after Defender's Colors chunk it takes an Impervia p.1
  bullet ("color options, including Black") instead of the p.2 Color & Finishes section.
  BM25 ranks the p.2 section as the best-matching Impervia chunk ("frame colors" +
  "impervia"), and fusing that with the dense ranking lifts it into the top 3.
* **Reranker (Q4 page).** The reranker is what gets the footnote's own page (p.3) into the
  top 3 for the page-level metric.

## Extra test set (`EXTRA_QUESTIONS.md`)

The sample key has only 8 answerable questions and 1 unanswerable one, too few to trust.
`EXTRA_QUESTIONS.md` adds 20 answerable questions (every answer checked against the
chunks) and 20 that the PDFs can't answer (checked to be absent: no prices, warranty
lengths, R-values, wind speeds, retailers and so on).

**Retrieval generalises.** Answer evidence found intact in one chunk, out of 20:

| config | top 3 | top 5 |
|---|---|---|
| naive + dense | 10 | 11 |
| naive + rerank | 13 | 14 |
| structured, dense | 18 | 19 |
| **structured, hybrid** | **20** | **20** |
| **structured, hybrid + rerank** | **20** | **20** |

The naive baseline mostly fails on table rows and footnotes, the same weaknesses the
sample set showed. Dense alone misses Q18 (obscure glass styles) at top 3 and Q25 (the
Satin Nickel restriction in footnote 16) at both depths; hybrid search fixes both.

**The "not in the documents" warning does not.** With the threshold at 0:

| | correct | score range |
|---|---|---|
| Answerable (should score ≥ 0) | 20 / 20 | 1.93 to 9.67 |
| Not answerable (should score < 0) | **12 / 20** | −4.67 to 4.94 |

The ranges overlap, so no threshold separates them perfectly. The misses share a topic
with a real chunk:
* "What caulk does Pella recommend for installing Defender windows?" scores 4.94 against
  the chunk about precise installation with pre-drilled holes.
* "How much does an Impervia patio door panel weigh?" scores 3.61 against the patio
  door's spec row of dimensions.
* "How should Impervia frames be cleaned?" scores 1.58 against the finish that "will never
  need to be repainted".

The cross-encoder measures whether a chunk is *about* the question, not whether it
*contains the answer*. A threshold of about 2 would flag 18 of 20 here while keeping every
answerable question, but that number would be tuned on the test set itself, so I left the
threshold at 0 rather than overstate it.

## Tradeoffs and limitations

* **Layout heuristics are tuned on two documents.** The font-size thresholds (footnote ≤ 5.5 pt,
  heading ≥ 1.25× body) and the 15% column-width rule are generic ideas, but their values
  were checked on this pair only. A broader document set would need more test documents,
  not more rules.
* **Some section labels are imperfect.** On Impervia p.1 the "73x more impact resistant"
  bullets land under the heading "Revolutionary hardware", the nearest heading above them
  in that column. Retrieval is fine because the content is right, but the label shown to
  a user is off.
* **Graphics carry meaning the text can't capture.** The Defender glass-type matrix uses
  check-mark images, and colour swatches are images with captions. That information isn't
  in the index.
* **Answer generation costs a model call per question.** `query.py` returns evidence by
  default, as the brief asks; `--answer` adds a cited answer that declines correctly on the
  extra test set (20 of 20), at the price of an API call per question (a few cents at Opus 5.6
  prices, by estimate) and a dependency on the Anthropic API.
* **The reranker-only "not in the documents" warning misses on-topic questions.** Without
  `--answer`, it caught 12 of 20
  unanswerable questions in the extra test set. Questions on a topic the documents cover
  (installation, dimensions, finishes) but asking for a missing fact still score as
  answerable.
* **Sections can't span pages,** which is fine for spec sheets but not for reports.
* **Hand-written evidence check.** The `EVIDENCE` table in `evaluate.py` is my transcription of
  the sample key's Answer column, and the extra set's Evidence column is mine too.

## What I'd improve next

1. **Harder abstention tests.** Answer generation declined all 20 unanswerable questions,
   but they ask for facts plainly absent. The next test set should include near misses: a
   figure for the wrong product (a Defender question answered only for Impervia), a value
   for a style the table doesn't list, and questions whose answer is in a graphic the
   index can't see. Then decide whether the reranker threshold is still worth keeping as a
   cheap first filter in front of the LLM.
2. **More evaluation data before more heuristics.** The two keys now hold 28 answerable and
   21 unanswerable questions; even 20 more questions don't separate hybrid from
   hybrid + rerank. I'd grow this to ~100+ question→chunk pairs (LLM-drafted,
   human-checked), with a separate held-out set for tuning thresholds, and track
   recall@k / MRR in CI so parser changes are measured rather than eyeballed.
3. **Query routing and diversity.** For comparison questions ("Defender vs Impervia"), detect
   the product names and retrieve per product, or apply an MMR/per-source quota so the
   top-k spans both documents by construction rather than by luck.
4. **Metadata filters.** Product, chunk type and section are already stored. Filtering on
   them, e.g. `source = impervia` when the question names Impervia, is cheap precision.
5. **Vision fallback for graphics.** Pages with large image areas could go through a
   vision-language model to caption swatches and check-mark matrices.
6. **Production hardening.**
   * pgvector with `tsvector` full-text search for the lexical side, so hybrid runs in SQL.
   * Incremental ingest per file. Today any change re-embeds everything, which is fine at
     this size.
   * Model versioning in the table, and a bigger embedding model (bge-base/large, or an
     API model) once there's an eval to show it pays off.

## Issues found in the provided code

* **`pg_load` crashed with the pgvector version in `requirements.txt`.** `screen.pg_load` did
  `[float(x) for x in r[3]]`, but pgvector ≥ 0.4 returns a non-iterable `Vector` object.
  That broke `python screen.py --store postgres` with `pgvector>=0.3` as pinned. I fixed it
  with a `vector_to_list` helper.
* **`SUPPORTED_SUFFIXES` was `.md/.txt` only,** while the documents are PDFs. It now includes
  `.pdf`.
* **The answer key's Q8 lists three Impervia solid colours; the PDF lists five.**
  `SAMPLE_QUESTIONS.md` gives Impervia's solid frame colours as White, Brown and Black.
  Impervia page 2, under "Solid-Color", lists White, Brown, Black, Tan and Morning Sky Gray.
  The `--answer` reply names all five, which is correct but goes beyond the key. The
  evaluation's evidence check uses the key's three colours, so it passes either way. I left
  `SAMPLE_QUESTIONS.md` unchanged.
