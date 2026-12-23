"""Core retrieval pipeline shared by ``ingest.py``, ``query.py`` and ``evaluate.py``.

Pipeline
--------
    PDF ──► layout-aware parse ──► structural chunks ──► local embeddings ──► store
                                                                               │
    question ──► embed ──► dense + BM25 (fused with RRF) ──► [cross-encoder] ──┘──► top-k

The interesting part is parsing + chunking (see ``parse_pdf`` and
``chunk_document``); the rest is deliberately small. Design rationale lives in
NOTES.md.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from screen import Chunk  # reuse the provided data model so display_store/pg_* work

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Local embedding model: 384 dimensions, ~130 MB, runs on CPU via ONNX.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Local cross-encoder used by --rerank: ~80 MB.
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# BGE models are trained with this instruction prefix on the *query* side only;
# fastembed doesn't add it, so embed_texts does.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Upper bound for packed section text: ~200 tokens, well under bge's 512-token
# limit, and small enough that one chunk is about one thing.
MAX_CHUNK_CHARS = 900

# A trailing piece of a section shorter than this is merged into the previous
# chunk rather than indexed on its own.
MIN_CHUNK_CHARS = 120

# Number of texts embedded per model call.
EMBED_BATCH_SIZE = 32

# File types ingest will read. Example: "docs/spec.pdf" is read, "docs/logo.png" is not.
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

# Part of the index fingerprint. Bump it when parsing or chunking changes, so
# indexes built by the old code are rebuilt instead of silently reused.
INDEX_VERSION = 2

# Blocks whose largest font is at or below this many points are small print:
# footnotes and disclosure pointers.
SMALL_PRINT_MAX_SIZE = 5.5

# A block is a heading when its font is at least this many times the page's
# body size. Example: body 8 pt -> headings are 10 pt and up.
HEADING_SIZE_RATIO = 1.25

# Headings are short; longer large-type blocks are treated as body text.
HEADING_MAX_CHARS = 80

# Table header text is searched for in this many points above the table's top edge.
TABLE_HEADER_BAND = 22

# Table characters smaller than this fraction of the table's median font size
# are superscripts (footnote markers).
SUPERSCRIPT_SIZE_RATIO = 0.75

# Chunks with fewer letters and digits than this are stray glyphs ("®", "™").
MIN_ALNUM_CHARS = 20


# --------------------------------------------------------------------------- #
# Small text helpers
# --------------------------------------------------------------------------- #

# Runs of spaces, tabs and non-breaking spaces, collapsed to one space by clean().
_WHITESPACE = re.compile(r"[ \t\u00a0]+")

# Control characters. Example: \x07 (BEL) appears in the Impervia PDF where
# InDesign put tab-like glyphs.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# A footnote marker in chunk text. Example: "[4]" or "[2,6,7]".
_MARKER = re.compile(r"\[([\d,]+)\]")


# Print a progress or warning message to stderr, so stdout stays clean for
# results (query.py --json pipes stdout to other tools).
#   message:  the text to print. Example: "Stored 69 chunks in .index/index.json"
def log(message: str) -> None:
    print(message, file=sys.stderr)


# Remove control characters and collapse runs of whitespace, so text from
# different PDF producers compares and embeds the same way.
#   text:  raw text from a PDF span or table cell. Example: "73x\x07 more   impact"
# Returns the cleaned text. Example: "73x more impact"
def clean(text: str) -> str:
    text = _CONTROL_CHARS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


# Join the visual lines of a text block into running text. Spec sheets break
# lines inside hyphenated compounds ("single-\nhung"), not inside syllables,
# so a trailing hyphen is kept and the next line is glued on without a space.
#   lines:  the block's lines, top to bottom.
#           Example: ["automatically locking hardware on single-", "hung windows"]
# Returns one string. Example: "automatically locking hardware on single-hung windows"
def join_lines(lines: Iterable[str]) -> str:
    text = ""
    for line in (clean(raw_line) for raw_line in lines):
        if not line:
            continue
        if not text:
            text = line
        elif text.endswith("-"):
            text += line
        else:
            text += " " + line
    return text


# Turn heading text into a plain section name for chunk headers: no trademark
# symbols, no footnote markers.
#   text:  the heading as extracted. Example: "InsulShield® Low-E Glass[9]"
# Returns the plain name. Example: "InsulShield Low-E Glass"
def plain_title(text: str) -> str:
    return clean(_MARKER.sub("", text.replace("®", "").replace("™", "")))


# Find the footnotes a piece of text cites, so their text can be attached to it.
#   text:  chunk text containing markers. Example: "Andersen Fibrex[2,6,7] Pella ..."
# Returns the footnote numbers in order of appearance. Example: ["2", "6", "7"]
def cited_refs(text: str) -> list[str]:
    return [number for marker in _MARKER.findall(text)
            for number in marker.split(",") if number]


# --------------------------------------------------------------------------- #
# Parsed document model
# --------------------------------------------------------------------------- #

# One positioned piece of page content, as PyMuPDF groups it.
#   page:           1-indexed page number. Example: 2
#   bbox:           (x0, y0, x1, y1) in PDF points, origin top-left.
#                   Example: (648.0, 225.0, 743.0, 238.0)
#   text:           the block's text, with footnote markers as "[n]".
#   size:           the font size covering most of the block's characters. Example: 8.0
#   max_size:       the largest font size in the block. Example: 11.0
#   kind:           "body", "heading" or "footnote".
#   footnote_refs:  footnote numbers cited by superscripts. Example: ["4"]
#   column:         index of the page column the block sits in, 0 = leftmost.
@dataclass
class Block:
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    size: float
    max_size: float
    kind: str = "body"
    footnote_refs: list[str] = field(default_factory=list)
    column: int = 0

    # Left edge of the block, in points.
    @property
    def x0(self) -> float:
        return self.bbox[0]

    # Top edge of the block, in points (y grows downwards).
    @property
    def y0(self) -> float:
        return self.bbox[1]

    # Right edge of the block, in points.
    @property
    def x1(self) -> float:
        return self.bbox[2]

    # Bottom edge of the block, in points.
    @property
    def y1(self) -> float:
        return self.bbox[3]


# A table found on a page.
#   page:    1-indexed page number. Example: 2
#   bbox:    (x0, top, x1, bottom) in points.
#   header:  one name per column. Example: ["Window Styles", "Min. Width", ..., "FL #"]
#   rows:    cell text per row. Example: [["Single-Hung", "17.875\"", ...], ...]
#   column:  index of the page column the table sits in.
@dataclass
class Table:
    page: int
    bbox: tuple[float, float, float, float]
    header: list[str]
    rows: list[list[str]]
    column: int = 0


# Everything kept from one page.
#   number:  1-indexed page number. Example: 3
#   blocks:  text blocks outside tables, classified and assigned to columns.
#   tables:  tables on the page.
@dataclass
class ParsedPage:
    number: int
    blocks: list[Block]
    tables: list[Table]


# A whole parsed document.
#   source:     file name. Example: "impervia-spec-sheet-pros.pdf"
#   title:      human-readable title. Example: "Pella Impervia"
#   pages:      the parsed pages, in order.
#   footnotes:  footnote number -> (text, page it's printed on).
#               Example: {"2": ("Impact testing performance based on ...", 3)}
@dataclass
class ParsedDoc:
    source: str
    title: str
    pages: list[ParsedPage]
    footnotes: dict[str, tuple[str, int]]


# --------------------------------------------------------------------------- #
# PDF parsing: text blocks
# --------------------------------------------------------------------------- #

# A footnote's own text: its number, then the note. Example: "4 Warning: Screen will not ..."
_FOOTNOTE_START = re.compile(r"^(\d{1,2})\s+(\S.*)$", re.S)

# Text made only of footnote numbers. Example: "2, 6, 7"
_REF_ONLY = re.compile(r"^[\d,\s]+$")

# Pointer lines that carry no content. Example: "1, 2 See back cover for disclosures."
_SEE_BACK = re.compile(r"see back cover for disclosures", re.I)


# Recognise a superscript footnote marker and read its numbers. PyMuPDF sets
# bit 0 of a span's flags for superscript text.
#   span:  a PyMuPDF span dict. Example: {"text": "2, 6, 7", "flags": 5, "size": 4.7, ...}
# Returns the footnote numbers, or None if the span isn't a marker.
# Example: ["2", "6", "7"]
def _superscript_numbers(span: dict) -> list[str] | None:
    text = span["text"].strip()
    if not (span["flags"] & 1 and _REF_ONLY.match(text)):
        return None
    return [number for number in re.split(r"[,\s]+", text) if number]


# Read a PyMuPDF text block's lines, replacing superscript markers with "[n]"
# so a marker survives but doesn't fuse with the word before it ("Screens4").
#   raw:  a PyMuPDF block dict from page.get_text("dict").
# Returns (lines, footnote numbers cited, characters per font size).
# Example: (["Screens[4] "], ["4"], Counter({11.0: 7}))
def _read_block_lines(raw: dict) -> tuple[list[str], list[str], Counter[float]]:
    lines: list[str] = []
    refs: list[str] = []
    chars_per_size: Counter[float] = Counter()
    for line in raw.get("lines", []):
        parts: list[str] = []
        for span in line["spans"]:
            text = span["text"]
            if not text.strip():
                parts.append(text)
            elif (numbers := _superscript_numbers(span)) is not None:
                refs.extend(numbers)
                parts.append("[" + ",".join(numbers) + "] ")
            else:
                parts.append(text)
                chars_per_size[round(span["size"], 1)] += len(text.strip())
        lines.append("".join(parts))
    return lines, refs, chars_per_size


# Turn a PyMuPDF text block into a Block, or drop it when it holds no text
# or is a degenerate box PyMuPDF emits around images. Sprinklers.
#   raw:      a PyMuPDF block dict from page.get_text("dict").
#   page_no:  1-indexed page number. Example: 2
# Returns the Block, or None.
def _block_from_raw(raw: dict, page_no: int) -> Block | None:
    lines, refs, chars_per_size = _read_block_lines(raw)
    text = join_lines(lines)
    if not text or not chars_per_size:
        return None
    x0, y0, x1, y1 = raw["bbox"]
    if x1 <= x0 or y1 <= y0:
        return None
    return Block(page=page_no, bbox=(x0, y0, x1, y1), text=text,
                 size=chars_per_size.most_common(1)[0][0], max_size=max(chars_per_size),
                 footnote_refs=refs)


# Read all text blocks on a PDF page.
#   page:     a PyMuPDF page.
#   page_no:  1-indexed page number. Example: 1
# Returns the page's Blocks, in PyMuPDF's order.
def _page_blocks(page, page_no: int) -> list[Block]:
    blocks = []
    for raw in page.get_text("dict")["blocks"]:
        if raw["type"] == 0 and (block := _block_from_raw(raw, page_no)):
            blocks.append(block)
    return blocks


# Decide whether a block lies inside a table or its header band. Table text is
# chunked separately, row by row, so it must not also appear as body text.
#   block:   the block to test.
#   tables:  the page's tables.
# Returns True if the block's centre falls inside any table area.
def _in_table(block: Block, tables: list[Table]) -> bool:
    cx, cy = (block.x0 + block.x1) / 2, (block.y0 + block.y1) / 2
    return any(table.bbox[0] - 2 <= cx <= table.bbox[2] + 2
               and table.bbox[1] - TABLE_HEADER_BAND <= cy <= table.bbox[3] + 2
               for table in tables)


# Find the page's body font size, the reference for spotting headings and
# small print.
#   blocks:  the page's blocks.
# Returns the font size covering the most characters, or 10.0 for an empty
# page. Example: 8.0
def _body_font_size(blocks: list[Block]) -> float:
    chars_per_size: Counter[float] = Counter()
    for block in blocks:
        chars_per_size[block.size] += len(block.text)
    return chars_per_size.most_common(1)[0][0] if chars_per_size else 10.0


# Label one block as footnote, heading or body, by font size relative to the
# page's body text.
#   block:      the block to classify; its kind is set in place.
#   body_size:  the page's body font size. Example: 8.0
# Returns False if the block should be dropped (a "See back cover" pointer),
# True otherwise.
def _classify_block(block: Block, body_size: float) -> bool:
    small_print = block.max_size <= SMALL_PRINT_MAX_SIZE
    if small_print and _FOOTNOTE_START.match(block.text):
        block.kind = "footnote"
    elif small_print and _SEE_BACK.search(block.text):
        return False
    elif block.size >= body_size * HEADING_SIZE_RATIO and len(block.text) <= HEADING_MAX_CHARS:
        block.kind = "heading"
    return True


# Collect the footnotes printed on a page, so citing chunks can quote them.
#   blocks:   the page's classified blocks.
#   page_no:  1-indexed page number. Example: 3
# Returns footnote number -> (text, page).
# Example: {"2": ("Impact testing performance based on testing 10 samples ...", 3)}
def _page_footnotes(blocks: list[Block], page_no: int) -> dict[str, tuple[str, int]]:
    footnotes = {}
    for block in blocks:
        if block.kind == "footnote":
            match = _FOOTNOTE_START.match(block.text)
            footnotes[match.group(1)] = (match.group(2).strip(), page_no)
    return footnotes


# --------------------------------------------------------------------------- #
# PDF parsing: columns
# --------------------------------------------------------------------------- #

# Merge the horizontal extents of blocks into runs of content separated by
# gaps of at least min_gap points.
#   spans:    (x0, x1) of each block, sorted by x0. Example: [(26, 548), (603, 659), (700, 1125)]
#   min_gap:  the narrowest gap that separates runs. Example: 15.0
# Returns the runs as [x0, x1] lists. Example: [[26, 548], [603, 659], [700, 1125]]
def _content_runs(spans: list[tuple[float, float]], min_gap: float) -> list[list[float]]:
    runs: list[list[float]] = []
    for x0, x1 in spans:
        if runs and x0 - runs[-1][1] < min_gap:
            runs[-1][1] = max(runs[-1][1], x1)
        else:
            runs.append([x0, x1])
    return runs


# Find the first run narrower than min_width and merge it into whichever
# neighbour is closer. A narrow run is a column of row labels, not a page column.
#   runs:       the content runs; changed in place.
#   min_width:  the narrowest real column, in points. Example: 172.8
# Returns True if a run was merged, False if none was too narrow.
# Example: [[26, 548], [603, 659], [700, 1125]] -> [[26, 548], [603, 1125]]
def _merge_one_narrow_run(runs: list[list[float]], min_width: float) -> bool:
    for i, (x0, x1) in enumerate(runs):
        if x1 - x0 >= min_width:
            continue
        gap_left = x0 - runs[i - 1][1] if i > 0 else math.inf
        gap_right = runs[i + 1][0] - x1 if i + 1 < len(runs) else math.inf
        neighbour = i - 1 if gap_left <= gap_right else i + 1
        a, b = sorted((i, neighbour))
        runs[a:b + 1] = [[runs[a][0], max(runs[a][1], runs[b][1])]]
        return True
    return False


# Find the vertical gutters that separate a page's columns. Reading a
# multi-column spec sheet straight across the page interleaves unrelated text,
# so every block is later assigned to the column it sits in.
#   blocks:        the blocks (and table outlines) on the page.
#   page_width:    the page's width in points. Example: 1152.0
#   min_gap:       the narrowest white strip that can be a gutter. Example: 15.0
#   min_col_frac:  the narrowest column, as a fraction of the page width.
#                  Narrower strips separate a label from its value
#                  ("InsulShield Low-E Glass" | "Advanced Low-E ..."). Example: 0.15
# Returns the x position of each gutter, left to right.
# Example: [606.7] for Impervia page 2 (one gutter, two columns)
def _find_columns(blocks: list[Block], page_width: float, min_gap: float = 15.0,
                  min_col_frac: float = 0.15) -> list[float]:
    if not blocks:
        return []
    runs = _content_runs(sorted((block.x0, block.x1) for block in blocks), min_gap)
    while len(runs) > 1 and _merge_one_narrow_run(runs, min_col_frac * page_width):
        pass
    return [(runs[i][1] + runs[i + 1][0]) / 2 for i in range(len(runs) - 1)]


# Work out which column something sits in, from its horizontal centre.
#   x0, x1:   its left and right edges. Example: 648.0, 743.0
#   gutters:  output of _find_columns. Example: [606.7]
# Returns the column index, 0 = leftmost. Example: 1
def _column_of(x0: float, x1: float, gutters: list[float]) -> int:
    centre = (x0 + x1) / 2
    return sum(1 for gutter in gutters if centre > gutter)


# Record each block's and table's column, so sections are built per column.
#   blocks:      the page's kept blocks; their column is set in place.
#   tables:      the page's tables; their column is set in place.
#   page_no:     1-indexed page number. Example: 2
#   page_width:  the page's width in points. Example: 1224.0
def _assign_columns(blocks: list[Block], tables: list[Table], page_no: int,
                    page_width: float) -> None:
    # Footnotes run across columns at the page foot, so they don't shape the
    # layout; tables do, so their outlines count as blocks.
    layout = [block for block in blocks if block.kind != "footnote"]
    layout += [Block(page_no, table.bbox, "", 0, 0) for table in tables]
    gutters = _find_columns(layout, page_width)
    for block in blocks:
        block.column = _column_of(block.x0, block.x1, gutters)
    for table in tables:
        table.column = _column_of(table.bbox[0], table.bbox[2], gutters)


# --------------------------------------------------------------------------- #
# PDF parsing: tables
# --------------------------------------------------------------------------- #

# Reject what pdfplumber reports as a table but is really a decorative box:
# a real table has several rows and columns, mostly filled in.
#   rows:  pdfplumber's cell text per row. Example: [[""], [""]] for a box
# Returns True for a real table.
def _is_real_table(rows: list[list[str]]) -> bool:
    cells = [cell for row in rows for cell in row]
    return (len(rows) >= 2 and len(rows[0]) >= 3
            and sum(bool(cell) for cell in cells) >= 0.5 * len(cells))


# Read one table cell from its characters. Characters are assigned to the cell
# by their centre point, because a glyph straddling a cell border (the "." of
# ".13-.61") is otherwise lost. Small digits are superscript footnote markers
# and become "[n]" instead of fusing with the number before them.
#   chars:      pdfplumber character dicts for the whole table.
#   cell:       (x0, top, x1, bottom) of the cell.
#   body_size:  the table's median font size. Example: 6.5
# Returns the cell text. Example: '37-1/2"[8]' (printed as 37-1/2"⁸)
def _cell_text(chars: list[dict], cell: tuple[float, float, float, float],
               body_size: float) -> str:
    from pdfplumber.utils import extract_text as chars_to_text

    x0, top, x1, bottom = cell
    inside = [c for c in chars if x0 <= (c["x0"] + c["x1"]) / 2 < x1
              and top <= (c["top"] + c["bottom"]) / 2 < bottom]
    is_superscript = [c["size"] < SUPERSCRIPT_SIZE_RATIO * body_size and c["text"].isdigit()
                      for c in inside]
    main = chars_to_text([c for c, sup in zip(inside, is_superscript) if not sup]) or ""
    marker = "".join(c["text"] for c, sup in zip(inside, is_superscript) if sup)
    text = clean(main.replace("\n", " "))
    text = re.sub(r"(?<=[a-z])- (?=[A-Z])", "-", text)   # "Double- Hung" -> "Double-Hung"
    return text + (f"[{marker}]" if marker else "")


# Read every row of a table, cell by cell.
#   pdf_page:  the pdfplumber page.
#   found:     the pdfplumber table.
# Returns the non-empty rows.
# Example: [["Single-Hung", "17.875\"", "24.75\"", "53.125\"", ...], ...]
def _table_rows(pdf_page, found) -> list[list[str]]:
    chars = pdf_page.crop(found.bbox).chars
    sizes = sorted(c["size"] for c in chars)
    body_size = sizes[len(sizes) // 2] if sizes else 0
    rows = [[_cell_text(chars, cell, body_size) if cell is not None else ""
             for cell in row.cells]
            for row in found.rows]
    return [row for row in rows if any(row)]


# Rebuild a table's column headers. They span two lines and aren't ruled, so
# pdfplumber misses them; the words just above the table are assigned to
# columns by x position instead.
#   pdf_page:  the pdfplumber page.
#   found:     the pdfplumber table.
# Returns one header per column, "Column n" where none was found.
# Example: ["Window Styles", "Min. Width", "Min. Height", ..., "FL #"]
def _table_header(pdf_page, found) -> list[str]:
    x0, top, x1, _ = found.bbox
    edges = [cell[0] if cell else x0 for cell in found.rows[0].cells]
    band = pdf_page.within_bbox((x0, max(0, top - TABLE_HEADER_BAND), x1, top)).extract_words()
    header = [""] * len(edges)
    for word in sorted(band, key=lambda w: (round(w["top"]), w["x0"])):
        if word["x0"] >= edges[0] - 3:
            column = max(i for i, edge in enumerate(edges) if word["x0"] >= edge - 3)
        else:
            column = 0
        header[column] = (header[column] + " " + word["text"]).strip()
    return [name or f"Column {i + 1}" for i, name in enumerate(header)]


# Extract a page's tables with pdfplumber, whose cell segmentation is more
# reliable than PyMuPDF's on these files (PyMuPDF splits 17.875" across two
# cells in the Defender table).
#   pdf_page:  the pdfplumber page.
# Returns the page's real tables, with headers and rows.
def _extract_tables(pdf_page) -> list[Table]:
    tables: list[Table] = []
    for found in pdf_page.find_tables():
        first_pass = [[clean(cell or "") for cell in row] for row in found.extract()]
        if not _is_real_table([row for row in first_pass if any(row)]):
            continue
        tables.append(Table(page=pdf_page.page_number, bbox=tuple(found.bbox),
                            header=_table_header(pdf_page, found),
                            rows=_table_rows(pdf_page, found)))
    return tables


# --------------------------------------------------------------------------- #
# Document parsing
# --------------------------------------------------------------------------- #

# Parse one PDF page into classified, column-assigned blocks and tables.
#   page:      the PyMuPDF page.
#   pdf_page:  the same page opened with pdfplumber, for tables.
#   page_no:   1-indexed page number. Example: 2
# Returns the ParsedPage.
def _parse_pdf_page(page, pdf_page, page_no: int) -> ParsedPage:
    tables = _extract_tables(pdf_page)
    blocks = [block for block in _page_blocks(page, page_no) if not _in_table(block, tables)]
    body_size = _body_font_size(blocks)
    kept = [block for block in blocks if _classify_block(block, body_size)]
    _assign_columns(kept, tables, page_no, page.rect.width)
    return ParsedPage(page_no, kept, tables)


# Take the document title from the largest text on page 1, because PDF
# metadata titles here are unreliable ("1926_DS_B2B_SpecSheet_Final.pdf").
# Title fragments in big type ("Pella", "® Defender Series") are separate
# blocks, so all blocks within 80% of the largest size are joined.
#   pages:  the parsed pages.
#   path:   the file, whose name is the fallback. Example: Path("docs/impervia-spec-sheet-pros.pdf")
# Returns the title, at most 60 characters. Example: "Pella Impervia"
def _document_title(pages: list[ParsedPage], path: Path) -> str:
    first = pages[0].blocks if pages else []
    if not first:
        return path.stem
    biggest = max(block.max_size for block in first)
    big = sorted((block for block in first if block.max_size >= 0.8 * biggest),
                 key=lambda block: (block.y0, block.x0))
    return plain_title(" ".join(block.text for block in big))[:60] or path.stem


# Parse a PDF into pages of blocks and tables, plus its footnotes. PyMuPDF
# supplies positioned text with font sizes; pdfplumber supplies tables.
#   path:  the PDF. Example: Path("docs/defender-series-vinyl-windows-spec-sheet.pdf")
# Returns the ParsedDoc.
def parse_pdf(path: Path) -> ParsedDoc:
    import pdfplumber
    import pymupdf

    pages: list[ParsedPage] = []
    footnotes: dict[str, tuple[str, int]] = {}
    with pdfplumber.open(path) as plumb:
        for page_no, page in enumerate(pymupdf.open(path), start=1):
            parsed = _parse_pdf_page(page, plumb.pages[page_no - 1], page_no)
            footnotes.update(_page_footnotes(parsed.blocks, page_no))
            pages.append(parsed)
    return ParsedDoc(source=path.name, title=_document_title(pages, path),
                     pages=pages, footnotes=footnotes)


# Split plain text into paragraphs at blank lines.
#   text:  the file's text. Example: "# Warranty\n\nAll windows ...\n\n## Pricing\n\n..."
# Returns the non-empty paragraphs.
# Example: ["# Warranty", "All windows ...", "## Pricing", "..."]
def _paragraphs(text: str) -> list[str]:
    return [para for para in re.split(r"\n\s*\n", text) if para.strip()]


# Turn a plain-text paragraph into a Block, so text files go through the same
# chunker as PDFs. Coordinates are synthetic: one "line" 10 points tall per
# paragraph, in order.
#   index:            the paragraph's position in the file. Example: 2
#   para:             the paragraph. Example: "## Pricing"
#   detect_headings:  treat paragraphs starting with "#" as markdown headings.
# Returns the Block. For the example: a heading block with text "Pricing".
def _paragraph_block(index: int, para: str, detect_headings: bool) -> Block:
    heading = detect_headings and para.lstrip().startswith("#")
    text = para.lstrip("# ") if detect_headings else para
    size = 12 if heading else 10
    return Block(page=1, bbox=(0, 10.0 * index, 1, 10.0 * index + 5),
                 text=clean(text.replace("\n", " ")), size=size, max_size=size,
                 kind="heading" if heading else "body")


# Parse a .md or .txt file as one page of paragraphs, with markdown headings
# as section headings.
#   path:  the file. Example: Path("docs/sub/notes.md")
# Returns the ParsedDoc, titled with the file name.
def parse_text(path: Path) -> ParsedDoc:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [_paragraph_block(i, para, detect_headings=True)
              for i, para in enumerate(_paragraphs(text))]
    return ParsedDoc(path.name, path.stem, [ParsedPage(1, blocks, [])], {})


# --------------------------------------------------------------------------- #
# Chunking: sections
# --------------------------------------------------------------------------- #

# Find the heading an item belongs under: the nearest heading above it in the
# same column.
#   column:    the item's column. Example: 1
#   top:       the item's top edge in points. Example: 304.0
#   headings:  the page's heading blocks.
# Returns the heading, or None if nothing in that column is above the item.
def _section_of(column: int, top: float, headings: list[Block]) -> Block | None:
    above = [h for h in headings if h.column == column and h.y0 <= top + 1]
    return max(above, key=lambda h: h.y0, default=None)


# Group a page's body blocks by the heading they fall under.
#   blocks:  the page's blocks.
# Returns (headings, groups), where groups maps id(heading) to its body blocks,
# with None as the key for blocks above every heading.
def _group_by_section(blocks: list[Block]) -> tuple[list[Block], dict[int | None, list[Block]]]:
    headings = [block for block in blocks if block.kind == "heading"]
    groups: dict[int | None, list[Block]] = {}
    for block in blocks:
        if block.kind == "body":
            heading = _section_of(block.column, block.y0, headings)
            groups.setdefault(id(heading) if heading else None, []).append(block)
    return headings, groups


# Group a page into sections, after demoting "headings" that have nothing
# under them. Big-type blocks such as the "73x / more impact-resistant"
# callouts are content, not headings, and would otherwise be lost.
#   blocks:  the page's blocks; demoted headings change kind in place.
# Returns the (heading or None, body blocks) sections, ordered by column and
# then vertical position.
def _page_sections(blocks: list[Block]) -> list[tuple[Block | None, list[Block]]]:
    headings, groups = _group_by_section(blocks)
    for heading in headings:
        if id(heading) not in groups:
            heading.kind = "body"
    headings, groups = _group_by_section(blocks)
    by_id = {id(heading): heading for heading in headings}

    # Sort key placing a section by its heading, or by its topmost block when
    # it has no heading.
    #   item:  (heading id or None, the section's blocks), as in groups.
    # Returns (column, top edge). Example: (1, 225.0)
    def position(item: tuple[int | None, list[Block]]) -> tuple[int, float]:
        heading_id, members = item
        anchor = by_id.get(heading_id) or min(members, key=lambda block: block.y0)
        return anchor.column, anchor.y0

    return [(by_id.get(heading_id), members)
            for heading_id, members in sorted(groups.items(), key=position)]


# Order a section's blocks top to bottom, and left to right within a visual
# row. Labels sit left of their values ("InsulShield Low-E Glass" |
# "Advanced Low-E insulating ..."), so blocks whose tops line up form one row.
#   blocks:     the section's blocks.
#   tolerance:  how far apart (points) two tops can be and still share a row. Example: 3.0
# Returns the blocks in reading order.
def _reading_order(blocks: list[Block], tolerance: float = 3.0) -> list[Block]:
    rows: list[list[Block]] = []
    for block in sorted(blocks, key=lambda b: b.y0):
        if rows and block.y0 - rows[-1][0].y0 <= tolerance:
            rows[-1].append(block)
        else:
            rows.append([block])
    return [block for row in rows for block in sorted(row, key=lambda b: b.x0)]


# --------------------------------------------------------------------------- #
# Chunking: packing text into chunks
# --------------------------------------------------------------------------- #

# A bullet character and the whitespace around it. Example: " • "
_BULLET = re.compile(r"\s*•\s*")

# A sentence boundary: whitespace after ". ! ?" and before a capital or digit.
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


# Split one over-long unit at sentence boundaries into pieces of at most
# MAX_CHUNK_CHARS: the fallback when a single bullet is too big for a chunk.
#   unit:  text longer than MAX_CHUNK_CHARS.
# Returns the pieces, in order.
def _split_sentences(unit: str) -> list[str]:
    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE.split(unit):
        if buffer and len(buffer) + len(sentence) + 1 > MAX_CHUNK_CHARS:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        pieces.append(buffer)
    return pieces


# Split section text into units that must not be cut: bullet items. Each
# bullet on these marketing pages is one claim with a bold lead-in.
#   text:  a section's text in reading order.
#          Example: "• Noise reduction From the roar ... • ENERGY STAR® certified Pella ..."
# Returns the units, over-long ones split by sentence.
# Example: ["Noise reduction From the roar ...", "ENERGY STAR® certified Pella ..."]
def _units(text: str) -> list[str]:
    units: list[str] = []
    for part in (p.strip() for p in _BULLET.split(text)):
        if not part:
            continue
        if len(part) <= MAX_CHUNK_CHARS:
            units.append(part)
        else:
            units.extend(_split_sentences(part))
    return units


# Pack units greedily into chunks of at most MAX_CHUNK_CHARS, without overlap,
# folding a too-short last chunk into the one before.
#   units:  output of _units, in order.
# Returns the chunk bodies, units separated by newlines.
def _pack(units: list[str]) -> list[str]:
    chunks: list[str] = []
    for unit in units:
        if chunks and len(chunks[-1]) + len(unit) + 1 <= MAX_CHUNK_CHARS:
            chunks[-1] += "\n" + unit
        else:
            chunks.append(unit)
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_CHARS:
        chunks[-2] += "\n" + chunks.pop()
    return chunks


# Build the "Footnotes:" line appended to a chunk, so the evidence for a claim
# travels with it even when the footnote is printed pages later.
#   refs:  footnote numbers the chunk cites, possibly repeated. Example: ["2", "3"]
#   doc:   the document, for its footnote texts.
# Returns the appendix, or "" if none of the refs is a known footnote.
# Example: "\nFootnotes: [2] Impact testing ... [3] Pella® Impervia® windows ..."
def _footnote_appendix(refs: Iterable[str], doc: ParsedDoc) -> str:
    known = list(dict.fromkeys(ref for ref in refs if ref in doc.footnotes))
    if not known:
        return ""
    return "\nFootnotes: " + " ".join(f"[{ref}] {doc.footnotes[ref][0]}" for ref in known)


# --------------------------------------------------------------------------- #
# Chunking: chunk records
# --------------------------------------------------------------------------- #

# Build one chunk record. Every chunk starts with a context line
# "<doc title> > <section> (page N)", so it is self-describing once it is cut
# loose from the page.
#   doc:      the document it comes from.
#   kind:     "text", "table_row", "table_summary" or "footnote".
#   page:     1-indexed page number. Example: 2
#   section:  the section name, "" for none. Example: "Color & Finishes"
#   body:     the chunk content.
#   extra:    additional metadata. Example: table_index=0, row_index=3
# Returns {"text": ..., plus metadata}.
# Example text: "Pella Impervia > Color & Finishes (page 2)\nFrame Colors ..."
def _make_chunk(doc: ParsedDoc, kind: str, page: int, section: str, body: str,
                **extra: Any) -> dict[str, Any]:
    location = f"{doc.title} > {section}" if section else doc.title
    return {"text": f"{location} (page {page})\n{body}", "source": doc.source,
            "doc_title": doc.title, "page": page, "section": section, "chunk_type": kind,
            **extra}


# Chunk one section's text, attaching the footnotes each chunk cites. A
# marker on the heading itself ("Screens⁴") covers every chunk of the section.
#   doc:      the document.
#   page_no:  1-indexed page number. Example: 2
#   heading:  the section heading, or None for text above every heading.
#   blocks:   the section's body blocks.
# Returns "text" chunk records.
def _section_chunks(doc: ParsedDoc, page_no: int, heading: Block | None,
                    blocks: list[Block]) -> list[dict[str, Any]]:
    section = plain_title(heading.text) if heading else ""
    heading_refs = heading.footnote_refs if heading else []
    text = "\n".join(block.text for block in _reading_order(blocks))
    chunks = []
    for body in _pack(_units(text)):
        if sum(ch.isalnum() for ch in body) < MIN_ALNUM_CHARS:
            continue
        cited = list(dict.fromkeys(heading_refs + cited_refs(body)))
        chunks.append(_make_chunk(doc, "text", page_no, section,
                                  body + _footnote_appendix(cited, doc),
                                  footnote_refs=sorted(set(cited), key=int)))
    return chunks


# Chunk a table: one chunk per row, written as "Header: value | ...", so a
# chunk boundary can never separate a style name from its numbers; plus one
# summary chunk listing every row, for "which styles are available" questions.
#   doc:          the document.
#   page_no:      1-indexed page number. Example: 2
#   table:        the table.
#   table_index:  the table's position on the page. Example: 0
#   headings:     the page's headings, to name the table's section.
# Returns the "table_row" records followed by one "table_summary" record.
# Example row text: "Table row: Window Styles: Double-Hung | Min. Width: 17.875\" | ..."
def _table_chunks(doc: ParsedDoc, page_no: int, table: Table, table_index: int,
                  headings: list[Block]) -> list[dict[str, Any]]:
    heading = _section_of(table.column, table.bbox[1], headings)
    section = plain_title(heading.text) if heading else "Table"
    chunks = []
    for row_index, row in enumerate(table.rows):
        cells = " | ".join(f"{name}: {value}" for name, value in zip(table.header, row) if value)
        refs = cited_refs(cells)
        chunks.append(_make_chunk(doc, "table_row", page_no, section,
                                  f"Table row: {cells}" + _footnote_appendix(refs, doc),
                                  table_index=table_index, row_index=row_index,
                                  footnote_refs=sorted(set(refs), key=int)))
    first_column = "; ".join(row[0] for row in table.rows if row and row[0])
    chunks.append(_make_chunk(doc, "table_summary", page_no, section,
                              f"Table columns: {', '.join(table.header)}.\n"
                              f"{table.header[0]} listed: {first_column}.",
                              table_index=table_index))
    return chunks


# Chunk the footnotes printed on a page: one per footnote, on the page where
# it is printed, which is where the answer key expects it.
#   doc:   the document.
#   page:  the parsed page.
# Returns "footnote" chunk records.
# Example text: "... (page 1)\nFootnote 4: Warning: Screen will not stop child or pet ..."
def _footnote_chunks(doc: ParsedDoc, page: ParsedPage) -> list[dict[str, Any]]:
    chunks = []
    for block in page.blocks:
        if block.kind == "footnote":
            match = _FOOTNOTE_START.match(block.text)
            chunks.append(_make_chunk(doc, "footnote", page.number, "Footnotes / disclosures",
                                      f"Footnote {match.group(1)}: {match.group(2).strip()}",
                                      footnote_number=int(match.group(1))))
    return chunks


# Chunk one page: section text first, then tables, then footnotes.
#   doc:   the document.
#   page:  the parsed page.
# Returns the page's chunk records.
def _page_chunks(doc: ParsedDoc, page: ParsedPage) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for heading, blocks in _page_sections(page.blocks):
        chunks += _section_chunks(doc, page.number, heading, blocks)
    headings = [block for block in page.blocks if block.kind == "heading"]
    for table_index, table in enumerate(page.tables):
        chunks += _table_chunks(doc, page.number, table, table_index, headings)
    chunks += _footnote_chunks(doc, page)
    return chunks


# Turn a parsed document into chunk records ready to embed. See NOTES.md for
# the rationale behind the three chunk types (section text, table rows,
# footnotes).
#   doc:  the parsed document.
# Returns {"text", **metadata} records, numbered in order with their length.
# Example metadata: {"source": "impervia-spec-sheet-pros.pdf", "page": 2,
#                    "section": "Window Hardware", "chunk_type": "text",
#                    "footnote_refs": ["16"], "chunk_index": 37, "char_count": 712}
def chunk_document(doc: ParsedDoc) -> list[dict[str, Any]]:
    chunks = [chunk for page in doc.pages for chunk in _page_chunks(doc, page)]
    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index
        chunk["char_count"] = len(chunk["text"])
    return chunks


# Chunk plain text held in memory, for screen.py's chunk_text. Unlike
# parse_text, "#" lines are not treated as headings.
#   text:    the text. Example: "First paragraph.\n\nSecond paragraph."
#   source:  a name for the text, used as source and title. Example: "notes.md"
# Returns chunk records, as chunk_document.
def chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    blocks = [_paragraph_block(i, para, detect_headings=False)
              for i, para in enumerate(_paragraphs(text))]
    doc = ParsedDoc(source, Path(source).stem, [ParsedPage(1, blocks, [])], {})
    return chunk_document(doc)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

# List the documents to ingest: supported files under a folder, recursively,
# skipping hidden ones, in a fixed order so chunk ids are deterministic.
#   docs_dir:  the folder. Example: Path("docs")
# Returns the file paths, sorted. Exits with a message if the folder is missing.
# Example: [Path("docs/defender-series-vinyl-windows-spec-sheet.pdf"),
#           Path("docs/impervia-spec-sheet-pros.pdf")]
def list_documents(docs_dir: Path) -> list[Path]:
    if not docs_dir.is_dir():
        raise SystemExit(f"docs folder not found: {docs_dir}")
    return sorted(path for path in docs_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
                  and not any(part.startswith(".") for part in path.relative_to(docs_dir).parts))


# Parse one document, warning and skipping it instead of failing the whole
# run when the file is corrupt or holds no extractable text.
#   path:  the file. Example: Path("docs/impervia-spec-sheet-pros.pdf")
# Returns the ParsedDoc, or None if it was skipped.
def parse_document(path: Path) -> ParsedDoc | None:
    try:
        doc = parse_pdf(path) if path.suffix.lower() == ".pdf" else parse_text(path)
    except Exception as exc:
        log(f"WARNING: skipping {path.name}: {exc}")
        return None
    if not any(page.blocks or page.tables for page in doc.pages):
        hint = " (scanned? would need OCR)" if path.suffix.lower() == ".pdf" else ""
        log(f"WARNING: no extractable text in {path.name}{hint}")
        return None
    return doc


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

# Loaded models, kept for the life of the process: loading takes seconds,
# and query.py's interactive mode searches many times.
_MODELS: dict[str, Any] = {}


# Load the embedding model on first use.
# Returns the fastembed TextEmbedding.
def _embedding_model():
    if "embed" not in _MODELS:
        from fastembed import TextEmbedding
        _MODELS["embed"] = TextEmbedding(EMBED_MODEL)
    return _MODELS["embed"]


# Load the cross-encoder reranker on first use, so runs without --rerank
# never download or load it.
# Returns the fastembed TextCrossEncoder.
def _reranker_model():
    if "rerank" not in _MODELS:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _MODELS["rerank"] = TextCrossEncoder(RERANK_MODEL)
    return _MODELS["rerank"]


# Scale a vector to unit length, so a dot product is the cosine similarity.
#   vector:  the vector. Example: [3.0, 4.0]
# Returns the unit vector. Example: [0.6, 0.8]
def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


# Embed texts locally (no API calls), batched, with a consistency check.
#   texts:     the texts. Example: ["Pella Impervia > Grilles (page 2)\nGrilles are ..."]
#   is_query:  True for a search question, which gets BGE's query prefix;
#              False for chunk text.
# Returns one unit-length 384-d vector per text, in the same order.
def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    if is_query:
        texts = [BGE_QUERY_PREFIX + text for text in texts]
    vectors = [v.tolist() for v in _embedding_model().embed(texts, batch_size=EMBED_BATCH_SIZE)]
    dims = {len(vector) for vector in vectors}
    assert len(vectors) == len(texts) and len(dims) == 1, "embedding count/dimension mismatch"
    return [_normalise(vector) for vector in vectors]


# --------------------------------------------------------------------------- #
# Ingest + persistence
# --------------------------------------------------------------------------- #

# Libraries whose version changes the chunks or their vectors. A different
# PyMuPDF, for example, can group text into blocks differently and move a
# section heading, so their versions are part of the index fingerprint.
FINGERPRINT_LIBRARIES = ("pymupdf", "pdfplumber", "pdfminer.six", "fastembed")


# Report the installed versions of the libraries that shape the index.
# Returns "name=version" pairs joined by "|"; "missing" for one that isn't installed.
# Example: "pymupdf=2.2|pdfplumber=0.11.10|pdfminer.six=20260107|fastembed=0.10.0"
def _library_versions() -> str:
    versions = []
    for name in FINGERPRINT_LIBRARIES:
        try:
            versions.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            versions.append(f"{name}=missing")
    return "|".join(versions)


# Hash the documents, pipeline settings and library versions, so a saved
# index is reused only when nothing that shapes it has changed.
#   paths:  the documents, as list_documents returns them.
# Returns a 16-hex-digit fingerprint. Example: "1b995c73934b93e9"
def fingerprint(paths: list[Path]) -> str:
    settings = f"{INDEX_VERSION}|{EMBED_MODEL}|{MAX_CHUNK_CHARS}|{_library_versions()}"
    digest = hashlib.sha256(settings.encode())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


# Give a chunk a stable id: source, position and a content hash. Re-ingesting
# unchanged documents gives the same ids (no duplicates), and an edited chunk
# gets a new id, so its old database row can be removed.
#   path:   the source document. Example: Path("docs/impervia-spec-sheet-pros.pdf")
#   index:  the chunk's position in the document. Example: 7
#   text:   the chunk text.
# Returns the id. Example: "impervia-spec-sheet-pros::007::3fa1c09b"
def _chunk_id(path: Path, index: int, text: str) -> str:
    content_hash = hashlib.sha1(text.encode()).hexdigest()[:8]
    return f"{path.stem}::{index:03d}::{content_hash}"


# Chunk one parsed document into Chunk objects (not yet embedded), logging
# a one-line summary.
#   path:  the document file, for ids. Example: Path("docs/impervia-spec-sheet-pros.pdf")
#   doc:   the parsed document.
# Returns the chunks, with empty embeddings.
def _document_chunks(path: Path, doc: ParsedDoc) -> list[Chunk]:
    records = chunk_document(doc)
    table_count = sum(len(page.tables) for page in doc.pages)
    log(f"  {path.name}: {len(doc.pages)} pages, {len(records)} chunks "
        f"({len(doc.footnotes)} footnotes, {table_count} tables)")
    chunks = []
    for index, record in enumerate(records):
        text = record.pop("text")
        chunks.append(Chunk(id=_chunk_id(path, index, text), text=text,
                            embedding=[], metadata=record))
    return chunks


# Parse, chunk and embed every document in a folder.
#   docs_dir:  the folder. Example: Path("docs")
# Returns the embedded chunks of all documents, in order.
def build_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in list_documents(docs_dir):
        if (doc := parse_document(path)) is not None:
            chunks += _document_chunks(path, doc)
    for chunk, vector in zip(chunks, embed_texts([chunk.text for chunk in chunks])):
        chunk.embedding = vector
    return chunks


# Save chunks to the local index file. Writes a temporary file and renames
# it, so a crashed ingest never leaves half an index.
#   chunks:  the embedded chunks.
#   path:    the index file. Example: Path(".index/index.json")
#   fp:      the fingerprint the chunks were built from. Example: "1b995c73934b93e9"
def save_index(chunks: list[Chunk], path: Path, fp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"fingerprint": fp, "model": EMBED_MODEL,
            "chunks": [{"id": c.id, "text": c.text, "metadata": c.metadata,
                        "embedding": [round(x, 6) for x in c.embedding]} for c in chunks]}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


# Load chunks from the local index file, if it exists and is current.
#   path:  the index file. Example: Path(".index/index.json")
#   fp:    the fingerprint the index must match, or None to accept any index.
# Returns the chunks, or None if the file is missing or stale.
def load_index(path: Path, fp: str | None = None) -> list[Chunk] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if fp is not None and data.get("fingerprint") != fp:
        return None
    return [Chunk(**chunk) for chunk in data["chunks"]]


# --------------------------------------------------------------------------- #
# Retrieval: lexical
# --------------------------------------------------------------------------- #

# A search token: letters and digits, keeping internal "." and "-".
# Example: "double-hung", "53.125", "d256"
_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")

# Words too common to help lexical matching.
_STOP = set("a an and are as at be by can do does for from has have how i in is it of on or "
            "the to what which with".split())


# Split text into lower-case search tokens, without stop words.
#   text:  a chunk or question. Example: "What is the FL # for the Double-Hung?"
# Returns the tokens. Example: ["fl", "double-hung"]
def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOP]


# Okapi BM25 lexical scoring over a set of chunks. It catches exact
# identifiers (FL numbers, "ASTM D256", "double-hung") that a small dense
# model can blur together.
class BM25:

    # Index the documents: token counts, lengths and inverse document frequencies.
    #   docs:  the texts to score. Example: [chunk.text for chunk in chunks]
    #   k1:    term-frequency saturation; higher lets repeats count more. Example: 1.5
    #   b:     document-length normalisation, 0 (none) to 1 (full). Example: 0.75
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [_tokens(doc) for doc in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        document_frequency: Counter[str] = Counter(t for doc in self.docs for t in set(doc))
        n = len(self.docs)
        self.idf = {token: math.log(1 + (n - count + 0.5) / (count + 0.5))
                    for token, count in document_frequency.items()}
        self.tf = [Counter(doc) for doc in self.docs]

    # Score one document's token counts for the query tokens.
    #   query_tokens:  output of _tokens for the question.
    #   tf:            the document's token counts.
    #   length:        the document's token count.
    # Returns the BM25 score; 0 when no query token appears.
    def _score(self, query_tokens: list[str], tf: Counter[str], length: int) -> float:
        score = 0.0
        for token in query_tokens:
            if token in tf:
                count = tf[token]
                norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += self.idf[token] * count * (self.k1 + 1) / (count + norm)
        return score

    # Score every indexed document for a question.
    #   query:  the question. Example: "FL approval number sliding patio door"
    # Returns one score per document, in index order.
    def scores(self, query: str) -> list[float]:
        query_tokens = _tokens(query)
        return [self._score(query_tokens, tf, len(doc)) for tf, doc in zip(self.tf, self.docs)]


# --------------------------------------------------------------------------- #
# Retrieval: search
# --------------------------------------------------------------------------- #

# One search result.
#   chunk:    the retrieved chunk.
#   score:    the score it was ranked by (fusion or rerank score).
#   dense:    cosine similarity to the question. Example: 0.733
#   lexical:  BM25 score. Example: 6.23
#   rerank:   cross-encoder logit, or None without --rerank. Example: 4.80
@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float
    lexical: float
    rerank: float | None = None


# Combine rankings with reciprocal-rank fusion. RRF uses rank positions, not
# raw scores, so cosine and BM25 scores never need calibrating against each other.
#   rankings:  each ranking is chunk indexes, best first. Example: [[4, 0, 7], [0, 9]]
#   k:         damping constant; 60 is the standard value.
# Returns chunk index -> fused score. Example: {4: 0.0164, 0: 0.0325, 7: 0.0159, 9: 0.0161}
def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank + 1)
    return fused


# Compute the cosine similarity between a question and every chunk.
#   question:  the question. Example: "What temperature range is Impervia tested to?"
#   chunks:    the chunks, with unit-length embeddings.
# Returns one similarity per chunk, in order. Example: [0.61, 0.74, ...]
def _dense_scores(question: str, chunks: list[Chunk]) -> list[float]:
    query = embed_texts([question], is_query=True)[0]
    return [sum(a * b for a, b in zip(query, chunk.embedding)) for chunk in chunks]


# Rank chunks by dense similarity alone, or fused with BM25.
#   dense:    cosine similarity per chunk.
#   lexical:  BM25 score per chunk.
#   mode:     "dense" or "hybrid".
# Returns chunk index -> ranking score.
def _ranking_scores(dense: list[float], lexical: list[float], mode: str) -> dict[int, float]:
    dense_rank = sorted(range(len(dense)), key=lambda i: -dense[i])
    if mode == "dense":
        return {i: dense[i] for i in dense_rank}
    lexical_rank = [i for i in sorted(range(len(lexical)), key=lambda i: -lexical[i])
                    if lexical[i] > 0]
    return _rrf([dense_rank, lexical_rank])


# Re-score hits with the cross-encoder, which reads question and chunk
# together. It is slower but more precise, and its score can be thresholded
# for "not in the documents".
#   question:  the question.
#   hits:      candidate hits; their rerank and score fields are set in place.
# Returns the hits sorted by rerank score, best first.
def _rerank(question: str, hits: list[Hit]) -> list[Hit]:
    scores = list(_reranker_model().rerank(question, [hit.chunk.text for hit in hits]))
    for hit, score in zip(hits, scores):
        hit.rerank = float(score)
        hit.score = float(score)
    return sorted(hits, key=lambda hit: -hit.score)


# Find the chunks that best answer a question.
#   question:    the question. Example: "What is the FL approval number for the Impervia sliding patio door?"
#   chunks:      the chunks to search.
#   k:           how many results to return. Example: 5
#   mode:        "hybrid" (dense + BM25 fused with RRF) or "dense" (cosine only).
#   rerank:      re-score the top candidates with the cross-encoder.
#   candidates:  how many fused results the reranker re-scores. Example: 20
# Returns up to k hits, best first.
def search(question: str, chunks: list[Chunk], k: int = 5, mode: str = "hybrid",
           rerank: bool = False, candidates: int = 20) -> list[Hit]:
    if not chunks:
        return []
    dense = _dense_scores(question, chunks)
    lexical = BM25([chunk.text for chunk in chunks]).scores(question)
    ranking = _ranking_scores(dense, lexical, mode)
    order = sorted(ranking, key=lambda i: -ranking[i])
    keep = max(k, candidates) if rerank else k
    hits = [Hit(chunks[i], ranking[i], dense[i], lexical[i]) for i in order[:keep]]
    if rerank:
        hits = _rerank(question, hits)
    return hits[:k]
