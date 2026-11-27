"""Document ingestion, multi-format parsing, and smart text chunking."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


@dataclass(frozen=True)
class DocumentChunk:
    """Represents an indexed text chunk with source citation metadata."""

    chunk_id: str
    source: str
    page_or_section: str
    text: str
    word_count: int
    char_count: int


@dataclass
class ParsedDocument:
    """Parsed document container holding extracted pages/sections and metadata."""

    filename: str
    file_hash: str
    file_type: str
    sections: list[tuple[str, str]] = field(default_factory=list)

    @property
    def total_words(self) -> int:
        return sum(len(text.split()) for _, text in self.sections)

    @property
    def total_chars(self) -> int:
        return sum(len(text) for _, text in self.sections)

    @property
    def section_count(self) -> int:
        return len(self.sections)


def compute_file_hash(data: bytes) -> str:
    """Return a short SHA-256 hex digest for deduplicating uploaded files."""
    return hashlib.sha256(data).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Normalize whitespace and control characters while keeping paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive horizontal whitespace
    text = re.sub(r"[ \t\f\v]+", " ", text)
    # Collapse 3+ newlines into double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf_sections(data: bytes) -> list[tuple[str, str]]:
    """Extract per-page text from PDF bytes using pypdf with pdfplumber fallback."""
    sections: list[tuple[str, str]] = []

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            if cleaned:
                sections.append((f"Page {idx}", cleaned))
    except Exception:
        sections = []

    if sections:
        return sections

    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                raw = page.extract_text() or ""
                cleaned = clean_text(raw)
                if cleaned:
                    sections.append((f"Page {idx}", cleaned))
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF document: {exc}") from exc

    return sections


def _extract_docx_sections(data: bytes) -> list[tuple[str, str]]:
    """Extract paragraphs and tables from a Word (.docx) file."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    sections: list[tuple[str, str]] = []
    current_heading = "Document Body"
    buffer: list[str] = []

    for para in doc.paragraphs:
        text = clean_text(para.text)
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            if buffer:
                sections.append((current_heading, "\n\n".join(buffer)))
                buffer = []
            current_heading = text[:80]
        else:
            buffer.append(text)

    if buffer:
        sections.append((current_heading, "\n\n".join(buffer)))

    for t_idx, table in enumerate(doc.tables, start=1):
        rows: list[str] = []
        for row in table.rows:
            cells = [clean_text(cell.text) for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            sections.append((f"Table {t_idx}", "\n".join(rows)))

    return sections


def _extract_csv_sections(data: bytes) -> list[tuple[str, str]]:
    """Extract readable row blocks from a CSV file."""
    decoded = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []

    headers = [h.strip() or f"Col {i+1}" for i, h in enumerate(rows[0])]
    data_rows = rows[1:] if len(rows) > 1 else rows
    formatted_lines: list[str] = []
    for r_idx, row in enumerate(data_rows, start=1):
        pairs = [
            f"{headers[i] if i < len(headers) else f'Col {i+1}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            formatted_lines.append(f"Row {r_idx} — " + "; ".join(pairs))

    # Group every 25 rows into a section for clean citations
    sections: list[tuple[str, str]] = []
    batch_size = 25
    for start in range(0, len(formatted_lines), batch_size):
        end = min(start + batch_size, len(formatted_lines))
        sections.append(
            (f"Rows {start + 1}-{end}", "\n".join(formatted_lines[start:end]))
        )
    return sections


def _extract_markdown_or_text_sections(data: bytes) -> list[tuple[str, str]]:
    """Extract sections from plain text or Markdown using headings when present."""
    decoded = clean_text(data.decode("utf-8", errors="replace"))
    if not decoded:
        return []

    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(decoded))
    if not matches:
        return [("Section 1", decoded)]

    sections: list[tuple[str, str]] = []
    preamble = decoded[: matches[0].start()].strip()
    if preamble:
        sections.append(("Introduction", preamble))

    for i, match in enumerate(matches):
        title = match.group(2).strip()[:80]
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(decoded)
        body = decoded[body_start:body_end].strip()
        combined = f"{title}\n{body}".strip() if body else title
        sections.append((title, combined))

    return sections


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    """Parse an uploaded document into structured sections with metadata."""
    if not data:
        raise ValueError(f"'{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext}'. Supported: {supported}")

    file_hash = compute_file_hash(data)

    if ext == ".pdf":
        sections = _extract_pdf_sections(data)
    elif ext == ".docx":
        sections = _extract_docx_sections(data)
    elif ext == ".csv":
        sections = _extract_csv_sections(data)
    else:
        sections = _extract_markdown_or_text_sections(data)

    if not sections:
        raise ValueError(
            f"No readable text could be extracted from '{filename}'. "
            "If this is a scanned PDF, please run OCR first."
        )

    return ParsedDocument(
        filename=filename,
        file_hash=file_hash,
        file_type=ext.lstrip(".").upper(),
        sections=sections,
    )


def split_text_smart(
    text: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks along sentence or paragraph boundaries."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Split into sentence-like segments first, keeping paragraphs intact where possible
    segments = re.split(r"(?<=[.!?])\s+|\n{2,}", cleaned)
    segments = [seg.strip() for seg in segments if seg.strip()]

    # Fallback if a single segment exceeds chunk_size
    normalized_segments: list[str] = []
    for seg in segments:
        if len(seg) <= chunk_size:
            normalized_segments.append(seg)
        else:
            words = seg.split()
            cur: list[str] = []
            cur_len = 0
            for word in words:
                added = len(word) + (1 if cur else 0)
                if cur_len + added > chunk_size and cur:
                    normalized_segments.append(" ".join(cur))
                    cur = [word]
                    cur_len = len(word)
                else:
                    cur.append(word)
                    cur_len += added
            if cur:
                normalized_segments.append(" ".join(cur))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for seg in normalized_segments:
        added_len = len(seg) + (1 if current_parts else 0)
        if current_len + added_len > chunk_size and current_parts:
            chunk_text = " ".join(current_parts).strip()
            chunks.append(chunk_text)

            # Build overlap tail from the end of current_parts
            overlap_parts: list[str] = []
            overlap_len = 0
            for prev in reversed(current_parts):
                next_len = overlap_len + len(prev) + (1 if overlap_parts else 0)
                if next_len <= chunk_overlap:
                    overlap_parts.insert(0, prev)
                    overlap_len = next_len
                else:
                    break

            current_parts = overlap_parts + [seg]
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)
        else:
            current_parts.append(seg)
            current_len += added_len

    if current_parts:
        last_chunk = " ".join(current_parts).strip()
        if not chunks or last_chunk != chunks[-1]:
            chunks.append(last_chunk)

    return chunks


def build_chunks(
    documents: Sequence[ParsedDocument],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Convert parsed documents into flat indexed DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        chunk_counter = 0
        for section_label, section_text in doc.sections:
            pieces = split_text_smart(
                section_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for piece in pieces:
                chunk_counter += 1
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.file_hash}-{chunk_counter}",
                        source=doc.filename,
                        page_or_section=section_label,
                        text=piece,
                        word_count=len(piece.split()),
                        char_count=len(piece),
                    )
                )
    return all_chunks


def get_sample_documents() -> list[tuple[str, bytes]]:
    """Provide built-in sample knowledge base documents for instant live testing."""
    sample_md = """# DocChatAI Architecture & User Guide

## Overview
DocChatAI is a multi-document Retrieval-Augmented Generation (RAG) workspace built in Python and Streamlit. It lets users upload PDF, Word (.docx), Markdown, TXT, and CSV files and ask grounded natural-language questions with verifiable page and section citations.

## Hybrid Retrieval Engine
Unlike basic single-metric search, DocChatAI combines lexical BM25 keyword scoring with sublinear TF-IDF cosine similarity (unigrams and bigrams) using Reciprocal Rank Fusion (RRF). This ensures both exact entity lookups (such as invoice numbers, dates, and API names) and broader conceptual questions return high-precision context chunks.

## Supported Answer Modes
1. Smart Local Extractive Mode (Offline): Runs completely locally with zero API keys or internet access, synthesizing grounded answers directly from the highest-scoring document sentences.
2. Google Gemini Mode: Uses the official google-genai SDK (for example gemini-2.5-flash) with conversation history and retrieved evidence citations.
3. OpenAI & Local Ollama Mode: Connects to OpenAI models or any OpenAI-compatible local endpoint such as Ollama via custom base URLs.

## Security & Best Practices
- Uploaded files are processed in memory and deduplicated using SHA-256 content hashes.
- Chat responses include expandable source passages, similarity scores, and page/section labels to minimize hallucinations.
- Full chat transcripts can be exported to Markdown or JSON for documentation and auditability.
""".encode("utf-8")

    sample_csv = (
        "Component,Technology,Purpose,Offline Ready\n"
        "Frontend UI,Streamlit,Interactive chat workspace and analytics dashboard,Yes\n"
        "PDF Parser,pypdf + pdfplumber,Page-aware text extraction from PDFs,Yes\n"
        "Word Parser,python-docx,Paragraph heading and table extraction,Yes\n"
        "Hybrid Retriever,BM25 + TF-IDF + RRF,Fast hybrid lexical and semantic chunk ranking,Yes\n"
        "LLM Backends,Local / Gemini / OpenAI,Flexible grounded answer generation,Local mode Yes\n"
    ).encode("utf-8")

    return [
        ("DocChatAI_Guide.md", sample_md),
        ("Tech_Stack_Matrix.csv", sample_csv),
    ]
