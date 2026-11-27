"""Automated test suite for DocChatAI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from docx import Document as DocxDocument

from src.document_processor import (
    build_chunks,
    get_sample_documents,
    parse_document,
    split_text_smart,
)
from src.llm_engine import (
    PROVIDER_GEMINI,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    export_chat_json,
    export_chat_markdown,
    generate_answer,
    suggest_questions,
    summarize_chunks,
)
from src.retriever import HybridRetriever


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.add_heading("Project Alpha", level=1)
    doc.add_paragraph("Project Alpha reduces deployment latency by 45 percent across regions.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Target"
    table.rows[1].cells[0].text = "Uptime"
    table.rows[1].cells[1].text = "99.95%"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_minimal_pdf_bytes(text: str = "Hello DocChatAI PDF Revenue is 42 Million") -> bytes:
    """Construct a valid single-page PDF containing readable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_content)} >> stream\n".encode("latin-1")
        + stream_content
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_start = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def test_parse_markdown_and_csv_and_txt() -> None:
    md = b"# Intro\nDocChatAI supports hybrid retrieval.\n\n## Security\nUses SHA-256 hashing."
    parsed_md = parse_document("notes.md", md)
    assert parsed_md.file_type == "MD"
    assert parsed_md.section_count == 2
    assert parsed_md.sections[0][0] == "Intro"

    csv_bytes = b"Name,Role\nAlice,Engineer\nBob,Analyst\n"
    parsed_csv = parse_document("team.csv", csv_bytes)
    assert parsed_csv.file_type == "CSV"
    assert "Alice" in parsed_csv.sections[0][1]

    txt_doc = parse_document("readme.txt", b"Simple plain text file content for testing.")
    assert txt_doc.file_type == "TXT"
    assert txt_doc.total_words > 0


def test_parse_docx_and_pdf() -> None:
    parsed_docx = parse_document("report.docx", _make_docx_bytes())
    assert parsed_docx.file_type == "DOCX"
    combined = "\n".join(text for _, text in parsed_docx.sections)
    assert "45 percent" in combined
    assert "99.95%" in combined

    parsed_pdf = parse_document("brief.pdf", _make_minimal_pdf_bytes())
    assert parsed_pdf.file_type == "PDF"
    assert parsed_pdf.sections[0][0] == "Page 1"
    assert "42 Million" in parsed_pdf.sections[0][1]


def test_parse_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_document("empty.txt", b"")

    with pytest.raises(ValueError, match="Unsupported"):
        parse_document("archive.zip", b"1234")


def test_split_text_smart_validation_and_overlap() -> None:
    with pytest.raises(ValueError):
        split_text_smart("hello world", chunk_size=50, chunk_overlap=10)
    with pytest.raises(ValueError):
        split_text_smart("hello world", chunk_size=200, chunk_overlap=200)

    long_text = " ".join(f"Sentence {i} discusses hybrid retrieval performance." for i in range(40))
    chunks = split_text_smart(long_text, chunk_size=300, chunk_overlap=80)
    assert len(chunks) > 2
    assert all(len(c) <= 350 for c in chunks)


def test_hybrid_retriever_ranking_and_filtering() -> None:
    docs = [parse_document(name, data) for name, data in get_sample_documents()]
    chunks = build_chunks(docs, chunk_size=500, chunk_overlap=80)
    retriever = HybridRetriever(chunks)

    results = retriever.retrieve("How does Reciprocal Rank Fusion work?", top_k=3)
    assert len(results) == 3
    assert any("Reciprocal Rank Fusion" in r.chunk.text for r in results)

    scoped = retriever.retrieve("Streamlit", top_k=2, source_filter="Tech_Stack_Matrix.csv")
    assert scoped
    assert all(r.chunk.source == "Tech_Stack_Matrix.csv" for r in scoped)

    keywords = retriever.extract_top_keywords(limit=5)
    assert len(keywords) == 5


def test_generate_answer_local_and_provider_fallbacks() -> None:
    docs = [parse_document(name, data) for name, data in get_sample_documents()]
    chunks = build_chunks(docs, chunk_size=500, chunk_overlap=80)
    retriever = HybridRetriever(chunks)
    retrieved = retriever.retrieve("What file formats does DocChatAI support?", top_k=3)

    local_res = generate_answer("What file formats does DocChatAI support?", retrieved, provider=PROVIDER_LOCAL)
    assert local_res.provider_used == PROVIDER_LOCAL
    assert "PDF" in local_res.answer

    # Missing Gemini key gracefully falls back to Local mode
    no_key_res = generate_answer(
        "What file formats does DocChatAI support?",
        retrieved,
        provider=PROVIDER_GEMINI,
        model="gemini-2.5-flash",
        api_key="",
    )
    assert no_key_res.provider_used == PROVIDER_LOCAL
    assert no_key_res.fallback_notice is not None

    # Mocked Gemini success
    with patch("src.llm_engine._call_gemini", return_value="DocChatAI supports PDF, DOCX, MD, TXT, and CSV [Source 1]."):
        gemini_res = generate_answer(
            "What file formats?",
            retrieved,
            provider=PROVIDER_GEMINI,
            model="gemini-2.5-flash",
            api_key="fake-key",
        )
        assert gemini_res.provider_used == PROVIDER_GEMINI
        assert "PDF" in gemini_res.answer

    # Mocked OpenAI error falls back safely
    with patch("src.llm_engine._call_openai_compatible", side_effect=RuntimeError("network error")):
        openai_res = generate_answer(
            "What file formats?",
            retrieved,
            provider=PROVIDER_OPENAI,
            model="gpt-4o-mini",
            api_key="fake-key",
        )
        assert openai_res.provider_used == PROVIDER_LOCAL
        assert "fell back" in (openai_res.fallback_notice or "")


def test_summary_suggestions_and_exports() -> None:
    docs = [parse_document(name, data) for name, data in get_sample_documents()]
    chunks = build_chunks(docs, chunk_size=500, chunk_overlap=80)

    summary = summarize_chunks(chunks, provider=PROVIDER_LOCAL)
    assert "Executive Summary" in summary.answer
    assert len(summary.citations) > 0

    questions = suggest_questions(chunks, max_questions=4)
    assert 1 <= len(questions) <= 4

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there", "meta": {"provider": PROVIDER_LOCAL}},
    ]
    md = export_chat_markdown(messages, ["DocChatAI_Guide.md"])
    assert "# DocChatAI Conversation Export" in md
    assert "DocChatAI_Guide.md" in md

    parsed_json = json.loads(export_chat_json(messages, ["DocChatAI_Guide.md"]))
    assert parsed_json["documents"] == ["DocChatAI_Guide.md"]
    assert len(parsed_json["messages"]) == 2


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Click "Load Sample" button in sidebar
    load_btn = [b for b in at.sidebar.button if b.label == "Load Sample"][0]
    load_btn.click().run()
    assert not at.exception

    # Ask a question via chat_input
    at.chat_input[0].set_value("How does the Hybrid Retrieval Engine work?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
