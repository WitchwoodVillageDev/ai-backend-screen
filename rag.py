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
EMBED_MODEL = "BAAI/bge-small-en-v1.5"          # 384-d, ~130 MB, runs on CPU via ONNX
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB cross-encoder
# BGE models are trained with an instruction prefix on the *query* side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MAX_CHUNK_CHARS = 900     # ~200 tokens: well under bge's 512-token limit, small
                          # enough that one chunk is about one thing.
MIN_CHUNK_CHARS = 120     # trailing scraps smaller than this merge into the previous chunk
EMBED_BATCH_SIZE = 32
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}
INDEX_VERSION = 2         # bump when parsing/chunking changes so stale indexes rebuild


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(msg, file=sys.stderr)


_WS = re.compile(r"[ \t ]+")
# \x07 (BEL) appears in the Impervia PDF where InDesign put tab-like glyphs.
_JUNK = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean(text: str) -> str:
    text = _JUNK.sub(" ", text)
    return _WS.sub(" ", text).strip()


def join_lines(lines: Iterable[str]) -> str:
    """Join visual lines into running text; keep hyphenated compounds intact.

    Spec sheets hyphenate compounds ("single-\\nhung"), not syllables, so a
    trailing hyphen is kept and the next line is glued on without a space.
    """
    out = ""
    for line in (clean(l) for l in lines):
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-"):
            out += line
        else:
            out += " " + line
    return out


_MARKER = re.compile(r"\[([\d,]+)\]")


def plain_title(text: str) -> str:
    return clean(_MARKER.sub("", text.replace("®", "").replace("™", "")))


def cited_refs(text: str) -> list[str]:
    """Footnote numbers referenced by "[n]" / "[n,m]" markers in ``text``."""
    return [n for m in _MARKER.findall(text) for n in m.split(",") if n]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
@dataclass
class Block:
    """One positioned piece of page content."""

    page: int                       # 1-indexed
    bbox: tuple[float, float, float, float]
    text: str
    size: float                     # dominant font size of the block
    max_size: float
    kind: str = "body"              # body | heading | footnote
    footnote_refs: list[str] = field(default_factory=list)
    column: int = 0

    @property
    def x0(self) -> float: return self.bbox[0]
    @property
    def y0(self) -> float: return self.bbox[1]
    @property
    def x1(self) -> float: return self.bbox[2]
    @property
    def y1(self) -> float: return self.bbox[3]


@dataclass
class Table:
    page: int
    bbox: tuple[float, float, float, float]
    header: list[str]
    rows: list[list[str]]
    column: int = 0


@dataclass
class ParsedPage:
    number: int
    blocks: list[Block]
    tables: list[Table]


@dataclass
class ParsedDoc:
    source: str                     # file name, e.g. impervia-spec-sheet-pros.pdf
    title: str                      # human title, e.g. "Pella Impervia"
    pages: list[ParsedPage]
    footnotes: dict[str, tuple[str, int]]   # number -> (text, page)


_FOOTNOTE_START = re.compile(r"^(\d{1,2})\s+(\S.*)$", re.S)
_REF_ONLY = re.compile(r"^[\d,\s]+$")
_SEE_BACK = re.compile(r"see back cover for disclosures", re.I)


def _block_from_raw(raw: dict, page_no: int) -> Block | None:
    """Turn a PyMuPDF text block into a Block.

    Superscript digit spans (PyMuPDF flag bit 0) are footnote markers: they are
    pulled out of the text into ``footnote_refs`` and replaced by "[n]" so the
    reference survives but doesn't fuse with neighbouring words ("Screens4").
    """
    lines: list[str] = []
    refs: list[str] = []
    size_chars: Counter[float] = Counter()
    for line in raw.get("lines", []):
        parts: list[str] = []
        for span in line["spans"]:
            t = span["text"]
            if not t.strip():
                parts.append(t)
                continue
            is_sup = bool(span["flags"] & 1) and _REF_ONLY.match(t.strip())
            if is_sup:
                nums = [n for n in re.split(r"[,\s]+", t.strip()) if n]
                refs.extend(nums)
                parts.append("[" + ",".join(nums) + "] ")
            else:
                parts.append(t)
                size_chars[round(span["size"], 1)] += len(t.strip())
        lines.append("".join(parts))
    text = join_lines(lines)
    if not text or not size_chars:
        return None
    x0, y0, x1, y1 = raw["bbox"]
    if x1 <= x0 or y1 <= y0:            # PyMuPDF emits degenerate blocks for images
        return None
    return Block(page=page_no, bbox=(x0, y0, x1, y1), text=text,
                 size=size_chars.most_common(1)[0][0], max_size=max(size_chars),
                 footnote_refs=refs)


def _find_columns(blocks: list[Block], page_width: float, min_gap: float = 15.0,
                  min_col_frac: float = 0.15) -> list[float]:
    """Return x positions of vertical gutters (column separators).

    Spec sheets are multi-column; extracting text left-to-right across the
    page interleaves unrelated columns. A gutter is a vertical strip that no
    block crosses. Strips that would create a column narrower than
    ``min_col_frac`` of the page are ignored: those separate a row label from
    its value ("InsulShield Low-E Glass" | "Advanced Low-E ..."), not columns.
    """
    if not blocks:
        return []
    spans = sorted((b.x0, b.x1) for b in blocks)
    cols: list[list[float]] = []          # merged [x0, x1] runs of content
    for x0, x1 in spans:
        if cols and x0 - cols[-1][1] < min_gap:
            cols[-1][1] = max(cols[-1][1], x1)
        else:
            cols.append([x0, x1])
    min_w = min_col_frac * page_width
    merged = True
    while merged and len(cols) > 1:       # fold narrow runs into a neighbour
        merged = False
        for i, (x0, x1) in enumerate(cols):
            if x1 - x0 < min_w:
                # merge into the nearer neighbour
                gap_l = x0 - cols[i - 1][1] if i > 0 else math.inf
                gap_r = cols[i + 1][0] - x1 if i + 1 < len(cols) else math.inf
                j = i - 1 if gap_l <= gap_r else i + 1
                a, b = sorted((i, j))
                cols[a:b + 1] = [[cols[a][0], max(cols[a][1], cols[b][1])]]
                merged = True
                break
    return [(cols[i][1] + cols[i + 1][0]) / 2 for i in range(len(cols) - 1)]


def _column_of(x0: float, x1: float, gutters: list[float]) -> int:
    centre = (x0 + x1) / 2
    return sum(1 for g in gutters if centre > g)


def _extract_tables(pdf_page) -> list[Table]:
    """Extract tables with pdfplumber, recovering multi-line column headers.

    pdfplumber's cell segmentation is more reliable than PyMuPDF's on these
    files (PyMuPDF splits "17.875"" across cells in the Defender table). The
    header rows are not ruled, so they're rebuilt from the words just above the
    table, assigned to columns by x position.
    """
    tables: list[Table] = []
    for t in pdf_page.find_tables():
        rows = [[clean(c or "") for c in r] for r in t.extract()]
        rows = [r for r in rows if any(r)]
        cells = [c for r in rows for c in r]
        if len(rows) < 2 or len(rows[0]) < 3 or sum(bool(c) for c in cells) < 0.5 * len(cells):
            continue                     # pdfplumber also "finds" decorative boxes
        # Re-read each cell so superscript footnote markers (37-1/2"⁸) become "[8]"
        # instead of fusing with the number ("37-1/2"8").
        # Characters are assigned to cells by their centre point: a glyph that
        # straddles a cell border (the "." of ".13-.61") is otherwise lost.
        from pdfplumber.utils import extract_text as chars_to_text
        chars = pdf_page.crop(t.bbox).chars
        sizes = sorted(c["size"] for c in chars)
        body = sizes[len(sizes) // 2] if sizes else 0
        rows = []
        for row in t.rows:
            out_row = []
            for cell in row.cells:
                if cell is None:
                    out_row.append("")
                    continue
                cx0, ctop, cx1, cbottom = cell
                inside = [c for c in chars if cx0 <= (c["x0"] + c["x1"]) / 2 < cx1
                          and ctop <= (c["top"] + c["bottom"]) / 2 < cbottom]
                is_sup = [c["size"] < 0.75 * body and c["text"].isdigit() for c in inside]
                main = chars_to_text([c for c, sup in zip(inside, is_sup) if not sup]) or ""
                sup = "".join(c["text"] for c, s in zip(inside, is_sup) if s)
                text = clean(main.replace("\n", " "))
                text = re.sub(r"(?<=[a-z])- (?=[A-Z])", "-", text)   # "Double- Hung"
                out_row.append(text + (f"[{sup}]" if sup else ""))
            rows.append(out_row)
        rows = [r for r in rows if any(r)]
        x0, top, x1, bottom = t.bbox
        col_edges = [c[0] if c else None for c in t.rows[0].cells]
        col_edges = [e if e is not None else x0 for e in col_edges]
        band = pdf_page.within_bbox((x0, max(0, top - 22), x1, top)).extract_words()
        header = [""] * len(col_edges)
        for w in sorted(band, key=lambda w: (round(w["top"]), w["x0"])):
            idx = max(i for i, e in enumerate(col_edges) if w["x0"] >= e - 3) if w["x0"] >= col_edges[0] - 3 else 0
            header[idx] = (header[idx] + " " + w["text"]).strip()
        header = [h or f"Column {i + 1}" for i, h in enumerate(header)]
        tables.append(Table(page=pdf_page.page_number, bbox=(x0, top, x1, bottom),
                            header=header, rows=rows))
    return tables


def parse_pdf(path: Path) -> ParsedDoc:
    import pdfplumber
    import pymupdf

    pages: list[ParsedPage] = []
    footnotes: dict[str, tuple[str, int]] = {}
    doc = pymupdf.open(path)
    with pdfplumber.open(path) as plumb:
        for page_no, page in enumerate(doc, start=1):
            blocks = [b for raw in page.get_text("dict")["blocks"]
                      if raw["type"] == 0 and (b := _block_from_raw(raw, page_no))]
            tables = _extract_tables(plumb.pages[page_no - 1])

            # Drop text that belongs to a table (rows + header band): tables are
            # chunked separately, row by row.
            def in_table(b: Block) -> bool:
                cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                return any(t.bbox[0] - 2 <= cx <= t.bbox[2] + 2 and
                           t.bbox[1] - 22 <= cy <= t.bbox[3] + 2 for t in tables)
            blocks = [b for b in blocks if not in_table(b)]

            # Body size = font size covering the most characters on the page.
            weights: Counter[float] = Counter()
            for b in blocks:
                weights[b.size] += len(b.text)
            body_size = weights.most_common(1)[0][0] if weights else 10.0

            kept: list[Block] = []
            for b in blocks:
                if b.max_size <= 5.5 and (m := _FOOTNOTE_START.match(b.text)):
                    b.kind = "footnote"
                    footnotes[m.group(1)] = (m.group(2).strip(), page_no)
                elif b.max_size <= 5.5 and _SEE_BACK.search(b.text):
                    continue             # "1, 2 See back cover for disclosures." – a pointer, no content
                elif b.size >= body_size * 1.25 and len(b.text) <= 80:
                    b.kind = "heading"
                kept.append(b)

            gutters = _find_columns([b for b in kept if b.kind != "footnote"] +
                                    [Block(page_no, t.bbox, "", 0, 0) for t in tables],
                                    page.rect.width)
            for b in kept:
                b.column = _column_of(b.x0, b.x1, gutters)
            for t in tables:
                t.column = _column_of(t.bbox[0], t.bbox[2], gutters)
            pages.append(ParsedPage(page_no, kept, tables))

    # Title: the largest text on page 1 ("Pella Defender Series"). PDF metadata
    # titles here are unreliable ("1926_DS_B2B_SpecSheet_Final.pdf").
    first = pages[0].blocks if pages else []
    title = path.stem
    if first:
        biggest = max(b.max_size for b in first)
        big = sorted((b for b in first if b.max_size >= 0.8 * biggest), key=lambda b: (b.y0, b.x0))
        # Big title fragments ("Pella", "® Defender Series") are separate blocks.
        title = plain_title(" ".join(b.text for b in big))[:60] or path.stem
    return ParsedDoc(source=path.name, title=title, pages=pages, footnotes=footnotes)


def parse_text(path: Path) -> ParsedDoc:
    """Plain .md/.txt: one 'page', paragraphs as blocks, markdown headings as headings."""
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[Block] = []
    for i, para in enumerate(p for p in re.split(r"\n\s*\n", text) if p.strip()):
        heading = para.lstrip().startswith("#")
        # Synthetic coordinates: one "line" of height 10 per paragraph, in order.
        blocks.append(Block(page=1, bbox=(0, 10.0 * i, 1, 10.0 * i + 5),
                            text=clean(para.lstrip("# ").replace("\n", " ")),
                            size=12 if heading else 10, max_size=12 if heading else 10,
                            kind="heading" if heading else "body"))
    return ParsedDoc(path.name, path.stem, [ParsedPage(1, blocks, [])], {})


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def _section_of(item_col: int, item_y0: float, headings: list[Block]) -> Block | None:
    """Nearest heading above the item in the same column."""
    above = [h for h in headings if h.column == item_col and h.y0 <= item_y0 + 1]
    return max(above, key=lambda h: h.y0, default=None)


def _reading_order(blocks: list[Block], tol: float = 3.0) -> list[Block]:
    """Sort blocks top-to-bottom, left-to-right within visual rows.

    Inside a section, labels sit left of their values ("InsulShield Low-E
    Glass" | "Advanced Low-E insulating ..."), so blocks whose tops line up are
    read as one row.
    """
    rows: list[list[Block]] = []
    for b in sorted(blocks, key=lambda b: b.y0):
        if rows and b.y0 - rows[-1][0].y0 <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [b for row in rows for b in sorted(row, key=lambda b: b.x0)]


_BULLET = re.compile(r"\s*•\s*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _units(text: str) -> list[str]:
    """Split section text into atomic units: bullet items, else the whole text.

    Marketing pages are bullet lists where each bullet is one claim with a
    bolded lead-in; one bullet should never be split across chunks unless it
    alone exceeds the size limit.
    """
    parts = [p.strip() for p in _BULLET.split(text) if p.strip()]
    units: list[str] = []
    for p in parts:
        if len(p) <= MAX_CHUNK_CHARS:
            units.append(p)
            continue
        buf = ""                          # oversize: fall back to sentence packing
        for s in _SENTENCE.split(p):
            if buf and len(buf) + len(s) + 1 > MAX_CHUNK_CHARS:
                units.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            units.append(buf)
    return units


def _pack(units: list[str]) -> list[str]:
    """Greedy-pack units into chunks of at most MAX_CHUNK_CHARS (no overlap)."""
    chunks: list[str] = []
    for u in units:
        if chunks and len(chunks[-1]) + len(u) + 1 <= MAX_CHUNK_CHARS:
            chunks[-1] += "\n" + u
        else:
            chunks.append(u)
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_CHARS:
        chunks[-2] += "\n" + chunks.pop()
    return chunks


def _footnote_appendix(refs: Iterable[str], doc: ParsedDoc) -> str:
    seen = []
    for r in refs:
        if r in doc.footnotes and r not in seen:
            seen.append(r)
    if not seen:
        return ""
    return "\nFootnotes: " + " ".join(f"[{r}] {doc.footnotes[r][0]}" for r in seen)


def chunk_document(doc: ParsedDoc) -> list[dict[str, Any]]:
    """Turn a parsed document into chunk dicts: {"text", **metadata}.

    Three chunk types, each prefixed with a context line
    "<doc title> > <section> (page N)" so a chunk is self-describing once it
    is cut loose from the page:

    * table_row  – one per table row, rendered "Header: value | ..." so a
                   style name can never be separated from its numbers.
                   Plus one table_summary chunk listing the rows.
    * footnote   – one per footnote, on the page where the footnote is printed.
    * text       – section text (heading + its blocks in reading order),
                   packed from bullet units up to MAX_CHUNK_CHARS. Footnotes
                   cited in the chunk are resolved and appended, so the
                   evidence travels with the claim.
    """
    out: list[dict[str, Any]] = []

    def emit(kind: str, page: int, section: str, body: str, **extra: Any) -> None:
        header = f"{doc.title} > {section} (page {page})" if section else f"{doc.title} (page {page})"
        out.append({"text": f"{header}\n{body}", "source": doc.source, "doc_title": doc.title,
                    "page": page, "section": section, "chunk_type": kind, **extra})

    for page in doc.pages:
        def group(blocks: list[Block]) -> tuple[list[Block], dict[int | None, list[Block]]]:
            headings = [b for b in blocks if b.kind == "heading"]
            groups: dict[int | None, list[Block]] = {}
            for b in blocks:
                if b.kind == "body":
                    h = _section_of(b.column, b.y0, headings)
                    groups.setdefault(id(h) if h else None, []).append(b)
            return headings, groups

        headings, groups = group(page.blocks)
        # Big-type blocks with nothing under them are content, not headings
        # (e.g. the "73x / more impact-resistant" call-outs). Demote and regroup.
        for h in headings:
            if id(h) not in groups:
                h.kind = "body"
        headings, groups = group(page.blocks)
        by_id = {id(h): h for h in headings}

        # Sections in reading order: by column, then vertical position.
        def sec_key(item):
            hid, blocks = item
            ref = by_id.get(hid) or min(blocks, key=lambda b: b.y0)
            return (ref.column, ref.y0)

        for hid, blocks in sorted(groups.items(), key=sec_key):
            heading = by_id.get(hid)
            section = plain_title(heading.text) if heading else ""
            ordered = _reading_order(blocks)
            text = "\n".join(b.text for b in ordered)
            # A marker on the heading ("Screens⁴") covers the whole section.
            heading_refs = heading.footnote_refs if heading else []
            for body in _pack(_units(text)):
                if sum(ch.isalnum() for ch in body) < 20:
                    continue                 # stray glyphs: "®", "™"
                cited = list(dict.fromkeys(heading_refs + cited_refs(body)))
                emit("text", page.number, section, body + _footnote_appendix(cited, doc),
                     footnote_refs=sorted(set(cited), key=int))

        for t_idx, table in enumerate(page.tables):
            heading = _section_of(table.column, table.bbox[1], headings)
            section = plain_title(heading.text) if heading else "Table"
            for r_idx, row in enumerate(table.rows):
                cells = " | ".join(f"{h}: {v}" for h, v in zip(table.header, row) if v)
                refs = cited_refs(cells)
                emit("table_row", page.number, section,
                     f"Table row: {cells}" + _footnote_appendix(refs, doc),
                     table_index=t_idx, row_index=r_idx, footnote_refs=sorted(set(refs), key=int))
            first_col = "; ".join(r[0] for r in table.rows if r and r[0])
            emit("table_summary", page.number, section,
                 f"Table columns: {', '.join(table.header)}.\n{table.header[0]} listed: {first_col}.",
                 table_index=t_idx)

        for b in page.blocks:
            if b.kind == "footnote":
                m = _FOOTNOTE_START.match(b.text)
                emit("footnote", page.number, "Footnotes / disclosures",
                     f"Footnote {m.group(1)}: {m.group(2).strip()}", footnote_number=int(m.group(1)))

    for i, c in enumerate(out):
        c["chunk_index"] = i
        c["char_count"] = len(c["text"])
    return out


def chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    """Fallback chunker for plain text (used for .md/.txt and by screen.py)."""
    doc = ParsedDoc(source, Path(source).stem, [ParsedPage(1, [
        Block(1, (0, 10.0 * i, 1, 10.0 * i + 5), clean(p.replace("\n", " ")), 10, 10)
        for i, p in enumerate(x for x in re.split(r"\n\s*\n", text) if x.strip())], [])], {})
    return chunk_document(doc)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def list_documents(docs_dir: Path) -> list[Path]:
    """Supported files under ``docs_dir``, recursively, in a deterministic order."""
    if not docs_dir.is_dir():
        raise SystemExit(f"docs folder not found: {docs_dir}")
    return sorted(p for p in docs_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
                  and not any(part.startswith(".") for part in p.relative_to(docs_dir).parts))


def parse_document(path: Path) -> ParsedDoc | None:
    try:
        doc = parse_pdf(path) if path.suffix.lower() == ".pdf" else parse_text(path)
    except Exception as exc:              # one corrupt file shouldn't kill the run
        log(f"WARNING: skipping {path.name}: {exc}")
        return None
    if not any(p.blocks or p.tables for p in doc.pages):
        hint = " (scanned? would need OCR)" if path.suffix.lower() == ".pdf" else ""
        log(f"WARNING: no extractable text in {path.name}{hint}")
        return None
    return doc


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
_MODELS: dict[str, Any] = {}


def _embedder():
    if "embed" not in _MODELS:
        from fastembed import TextEmbedding
        _MODELS["embed"] = TextEmbedding(EMBED_MODEL)
    return _MODELS["embed"]


def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    """L2-normalised embeddings, one per text, same order. Local, no API calls."""
    if not texts:
        return []
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    vecs = [v.tolist() for v in _embedder().embed(texts, batch_size=EMBED_BATCH_SIZE)]
    dims = {len(v) for v in vecs}
    assert len(vecs) == len(texts) and len(dims) == 1, "embedding count/dimension mismatch"
    return [_normalise(v) for v in vecs]


def _normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


# --------------------------------------------------------------------------- #
# Ingest + persistence
# --------------------------------------------------------------------------- #
def fingerprint(paths: list[Path]) -> str:
    """Hash of file contents + pipeline config; a changed doc or config => re-ingest."""
    h = hashlib.sha256(f"{INDEX_VERSION}|{EMBED_MODEL}|{MAX_CHUNK_CHARS}".encode())
    for p in paths:
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def build_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in list_documents(docs_dir):
        doc = parse_document(path)
        if doc is None:
            continue
        pieces = chunk_document(doc)
        log(f"  {path.name}: {len(doc.pages)} pages, {len(pieces)} chunks "
            f"({len(doc.footnotes)} footnotes, {sum(len(p.tables) for p in doc.pages)} tables)")
        for i, piece in enumerate(pieces):
            text = piece.pop("text")
            # Stable id: source + position + content hash, so re-ingest is idempotent
            # and an edited chunk gets a new id.
            digest = hashlib.sha1(text.encode()).hexdigest()[:8]
            chunks.append(Chunk(id=f"{path.stem}::{i:03d}::{digest}", text=text,
                                embedding=[], metadata=piece))
    vectors = embed_texts([c.text for c in chunks])
    for c, v in zip(chunks, vectors):
        c.embedding = v
    return chunks


def save_index(chunks: list[Chunk], path: Path, fp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"fingerprint": fp, "model": EMBED_MODEL,
            "chunks": [{"id": c.id, "text": c.text, "metadata": c.metadata,
                        "embedding": [round(x, 6) for x in c.embedding]} for c in chunks]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)                     # atomic: a crashed ingest never leaves half an index


def load_index(path: Path, fp: str | None = None) -> list[Chunk] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if fp is not None and data.get("fingerprint") != fp:
        return None
    return [Chunk(**c) for c in data["chunks"]]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_STOP = set("a an and are as at be by can do does for from has have how i in is it of on or "
            "the to what which with".split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    """Tiny Okapi BM25. Catches exact identifiers (FL numbers, 'ASTM D256',
    'double-hung') that a small dense model can blur together."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [_tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df: Counter[str] = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = _tokens(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float                    # final score used for ranking
    dense: float                    # cosine similarity
    lexical: float                  # BM25
    rerank: float | None = None     # cross-encoder logit


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def search(question: str, chunks: list[Chunk], k: int = 5, mode: str = "hybrid",
           rerank: bool = False, candidates: int = 20) -> list[Hit]:
    """Return the top-k chunks for ``question``.

    mode: "dense" (cosine only) or "hybrid" (dense + BM25 fused with
    reciprocal-rank fusion – rank-based, so no score calibration needed).
    rerank: re-score the top ``candidates`` with a cross-encoder that reads
    question and chunk together (slower, more precise, and gives a score that
    can be thresholded for "not in the documents").
    """
    if not chunks:
        return []
    q = embed_texts([question], is_query=True)[0]
    dense = [sum(a * b for a, b in zip(q, c.embedding)) for c in chunks]
    lexical = BM25([c.text for c in chunks]).scores(question)
    dense_rank = sorted(range(len(chunks)), key=lambda i: -dense[i])
    if mode == "dense":
        fused = {i: dense[i] for i in dense_rank}
    else:
        lex_rank = [i for i in sorted(range(len(chunks)), key=lambda i: -lexical[i]) if lexical[i] > 0]
        fused = _rrf([dense_rank, lex_rank])
    order = sorted(fused, key=lambda i: -fused[i])
    hits = [Hit(chunks[i], fused[i], dense[i], lexical[i]) for i in order[:max(k, candidates if rerank else k)]]
    if rerank:
        if "rerank" not in _MODELS:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _MODELS["rerank"] = TextCrossEncoder(RERANK_MODEL)
        scores = list(_MODELS["rerank"].rerank(question, [h.chunk.text for h in hits]))
        for h, s in zip(hits, scores):
            h.rerank = float(s)
            h.score = float(s)
        hits.sort(key=lambda h: -h.score)
    return hits[:k]
