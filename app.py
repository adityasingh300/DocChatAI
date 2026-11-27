"""DocChatAI — Multi-Document Hybrid RAG Workspace built with Streamlit."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from src.document_processor import (
    SUPPORTED_EXTENSIONS,
    DocumentChunk,
    ParsedDocument,
    build_chunks,
    compute_file_hash,
    get_sample_documents,
    parse_document,
)
from src.llm_engine import (
    ALL_PROVIDERS,
    GEMINI_MODELS,
    HF_MODELS,
    OPENAI_MODELS,
    PROVIDER_GEMINI,
    PROVIDER_HUGGINGFACE,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    export_chat_json,
    export_chat_markdown,
    generate_answer,
    suggest_questions,
    summarize_chunks,
)
from src.retriever import HybridRetriever, RetrievedChunk

st.set_page_config(
    page_title="DocChatAI | Smart Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                    radial-gradient(circle at 88% 18%, rgba(129, 140, 248, 0.08), transparent 34%),
                    #0B1120;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #94A3B8;
        margin: 0;
    }
    .metric-card {
        background: rgba(17, 24, 39, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: left;
    }
    .metric-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.2rem;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .citation-pill {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "raw_files": {},        # file_hash -> (filename, bytes)
        "parsed_docs": [],      # list[ParsedDocument]
        "chunks": [],           # list[DocumentChunk]
        "retriever": None,      # HybridRetriever | None
        "messages": [],         # list[dict]
        "index_config": (750, 120),
        "pending_prompt": None,
        "upload_errors": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _rebuild_index(chunk_size: int, chunk_overlap: int) -> None:
    """Parse stored raw files and rebuild chunks + hybrid retriever."""
    parsed: list[ParsedDocument] = []
    errors: list[str] = []
    for _, (filename, raw_bytes) in st.session_state.raw_files.items():
        try:
            parsed.append(parse_document(filename, raw_bytes))
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    chunks: list[DocumentChunk] = build_chunks(
        parsed,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    st.session_state.parsed_docs = parsed
    st.session_state.chunks = chunks
    st.session_state.retriever = HybridRetriever(chunks) if chunks else None
    st.session_state.index_config = (chunk_size, chunk_overlap)
    st.session_state.upload_errors = errors


def _ingest_file_items(items: list[tuple[str, bytes]], chunk_size: int, chunk_overlap: int) -> int:
    """Add new unique files by SHA-256 hash and rebuild the index if anything changed."""
    added = 0
    errors: list[str] = []
    for filename, data in items:
        if not data:
            errors.append(f"{filename}: File is empty.")
            continue
        file_hash = compute_file_hash(data)
        if file_hash in st.session_state.raw_files:
            continue
        try:
            parse_document(filename, data)
            st.session_state.raw_files[file_hash] = (filename, data)
            added += 1
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if added > 0:
        _rebuild_index(chunk_size, chunk_overlap)
    if errors:
        st.session_state.upload_errors = errors
    return added


def _render_citations(citations: list[RetrievedChunk]) -> None:
    if not citations:
        return
    with st.expander(f"Sources & Evidence ({len(citations)} passages)", expanded=False):
        for idx, item in enumerate(citations, start=1):
            c = item.chunk
            st.markdown(
                f"**[Source {idx}] {c.source}** · `{c.page_or_section}` · "
                f"Relevance: `{item.score:.3f}` *(TF-IDF: {item.tfidf_score:.2f}, BM25: {item.bm25_score:.2f})*"
            )
            st.caption(c.text)
            if idx < len(citations):
                st.divider()


def _handle_user_query(
    prompt: str,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    top_k: int,
    source_filter: str,
) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    retriever: HybridRetriever | None = st.session_state.retriever
    if retriever is None:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Please upload at least one document or click **Load Sample Docs** in the sidebar first.",
                "meta": {"provider": PROVIDER_LOCAL, "model": "local-extractive-v1"},
                "citations": [],
            }
        )
        return

    retrieved = retriever.retrieve(
        query=prompt,
        top_k=top_k,
        source_filter=source_filter,
    )
    result = generate_answer(
        query=prompt,
        retrieved=retrieved,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        chat_history=st.session_state.messages[:-1],
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "citations": result.citations,
            "fallback_notice": result.fallback_notice,
            "meta": {
                "provider": result.provider_used,
                "model": result.model_used,
            },
        }
    )


def main() -> None:
    _init_session_state()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("## 📄 DocChatAI")
        st.caption("Hybrid RAG Document Intelligence")
        st.divider()

        st.subheader("1. Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
            accept_multiple_files=True,
            help="Supports PDF, Word (.docx), Markdown (.md), TXT, and CSV files.",
        )

        col_sample, col_clear_kb = st.columns(2)
        load_sample = col_sample.button("Load Sample", use_container_width=True)
        clear_kb = col_clear_kb.button("Clear Docs", use_container_width=True)

        st.divider()
        st.subheader("2. AI Engine")
        provider = st.selectbox("Answer Provider", ALL_PROVIDERS, index=0)

        api_key = ""
        base_url = ""
        if provider == PROVIDER_LOCAL:
            model = "local-extractive-v1"
            st.info("Runs 100% offline with zero API keys or model downloads.", icon="⚡")
        elif provider == PROVIDER_GEMINI:
            model = st.selectbox("Gemini Model", GEMINI_MODELS, index=0)
            api_key = st.text_input(
                "Gemini API Key",
                value=os.environ.get("GEMINI_API_KEY", ""),
                type="password",
                placeholder="AIza...",
            )
        elif provider == PROVIDER_OPENAI:
            model = st.selectbox("OpenAI / Local Model", OPENAI_MODELS, index=0)
            custom_model = st.text_input("Custom Model (optional)", value="")
            if custom_model.strip():
                model = custom_model.strip()
            api_key = st.text_input(
                "API Key",
                value=os.environ.get("OPENAI_API_KEY", ""),
                type="password",
                placeholder="sk-... (optional for Ollama)",
            )
            base_url = st.text_input(
                "Custom Base URL (optional)",
                value="",
                placeholder="http://localhost:11434/v1",
            )
        else:
            model = st.selectbox("HuggingFace Model", HF_MODELS, index=0)
            st.caption("Downloads weights on first run; falls back to Local Smart Mode if unavailable.")

        temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.2, 0.05)

        st.divider()
        st.subheader("3. Retrieval & Chunking")
        chunk_size = st.slider("Chunk Size (chars)", 250, 1500, 750, 50)
        max_overlap = max(0, chunk_size - 50)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            0,
            min(400, max_overlap),
            min(120, max_overlap),
            20,
        )
        top_k = st.slider("Top-K Evidence Passages", 1, 10, 4, 1)

        doc_names = [doc.filename for doc in st.session_state.parsed_docs]
        source_filter = st.selectbox(
            "Search Scope",
            ["All Documents"] + doc_names,
            index=0,
        )

        st.divider()
        st.subheader("4. Actions & Export")
        col_sum, col_clr_chat = st.columns(2)
        run_summary = col_sum.button("Summarize", use_container_width=True, disabled=not st.session_state.chunks)
        clear_chat = col_clr_chat.button("Clear Chat", use_container_width=True, disabled=not st.session_state.messages)

        if st.session_state.messages:
            md_export = export_chat_markdown(st.session_state.messages, doc_names)
            json_export = export_chat_json(st.session_state.messages, doc_names)
            c_md, c_json = st.columns(2)
            c_md.download_button(
                "Export .md",
                data=md_export,
                file_name="docchatai_transcript.md",
                mime="text/markdown",
                use_container_width=True,
            )
            c_json.download_button(
                "Export .json",
                data=json_export,
                file_name="docchatai_transcript.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()
        st.caption("Built by **Aditya Kumar** · [GitHub](https://github.com/adityasingh300)")

    # ---------------- Process Sidebar Actions ----------------
    if clear_kb:
        st.session_state.raw_files = {}
        st.session_state.parsed_docs = []
        st.session_state.chunks = []
        st.session_state.retriever = None
        st.session_state.upload_errors = []
        st.rerun()

    if clear_chat:
        st.session_state.messages = []
        st.rerun()

    if load_sample:
        _ingest_file_items(get_sample_documents(), chunk_size, chunk_overlap)

    if uploaded_files:
        new_items = [(uf.name, uf.getvalue()) for uf in uploaded_files]
        _ingest_file_items(new_items, chunk_size, chunk_overlap)

    if st.session_state.raw_files and st.session_state.index_config != (chunk_size, chunk_overlap):
        _rebuild_index(chunk_size, chunk_overlap)

    if run_summary and st.session_state.chunks:
        summary_res = summarize_chunks(
            st.session_state.chunks,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        st.session_state.messages.append({"role": "user", "content": "Generate an executive summary of the uploaded documents."})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": summary_res.answer,
                "citations": summary_res.citations,
                "fallback_notice": summary_res.fallback_notice,
                "meta": {"provider": summary_res.provider_used, "model": summary_res.model_used},
            }
        )

    # ---------------- Main Workspace ----------------
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">📄 DocChatAI — Intelligent Document Assistant</div>
            <p class="hero-subtitle">
                Multi-format Hybrid RAG workspace (BM25 + TF-IDF + RRF) with verifiable page &amp; section citations,
                offline smart synthesis, and optional Gemini / OpenAI / HuggingFace backends.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.upload_errors:
        for err in st.session_state.upload_errors:
            st.warning(err)

    parsed_docs: list[ParsedDocument] = st.session_state.parsed_docs
    chunks: list[DocumentChunk] = st.session_state.chunks
    total_words = sum(d.total_words for d in parsed_docs)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f"<div class='metric-card'><div class='metric-label'>Documents</div><div class='metric-value'>{len(parsed_docs)}</div></div>",
        unsafe_allow_html=True,
    )
    m2.markdown(
        f"<div class='metric-card'><div class='metric-label'>Indexed Chunks</div><div class='metric-value'>{len(chunks)}</div></div>",
        unsafe_allow_html=True,
    )
    m3.markdown(
        f"<div class='metric-card'><div class='metric-label'>Total Words</div><div class='metric-value'>{total_words:,}</div></div>",
        unsafe_allow_html=True,
    )
    m4.markdown(
        f"<div class='metric-card'><div class='metric-label'>Active Mode</div><div class='metric-value' style='font-size:0.98rem;'>{provider.split('(')[0].strip()}</div></div>",
        unsafe_allow_html=True,
    )

    st.write("")
    tab_chat, tab_explorer = st.tabs(["💬 Chat Workspace", "📊 Document Explorer"])

    with tab_chat:
        if not parsed_docs:
            st.info(
                "Upload one or more PDF, DOCX, Markdown, TXT, or CSV files in the sidebar — "
                "or click **Load Sample** to try DocChatAI right away."
            )
        else:
            suggestions = suggest_questions(chunks, max_questions=4)
            if suggestions and not st.session_state.messages:
                st.markdown("**Suggested Questions:**")
                cols = st.columns(len(suggestions))
                for idx, suggestion in enumerate(suggestions):
                    if cols[idx].button(suggestion, key=f"suggest_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = suggestion

        for msg in st.session_state.messages:
            role = msg.get("role", "assistant")
            with st.chat_message("user" if role == "user" else "assistant"):
                if msg.get("fallback_notice"):
                    st.warning(msg["fallback_notice"])
                st.markdown(msg.get("content", ""))
                meta = msg.get("meta")
                if role == "assistant" and meta:
                    st.caption(f"Engine: {meta.get('provider')} · Model: `{meta.get('model')}`")
                if role == "assistant" and msg.get("citations"):
                    _render_citations(msg["citations"])

        typed_prompt = st.chat_input("Ask a question about your documents...")
        active_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

        if active_prompt:
            _handle_user_query(
                prompt=active_prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                top_k=top_k,
                source_filter=source_filter,
            )
            st.rerun()

    with tab_explorer:
        if not parsed_docs:
            st.info("No documents indexed yet. Upload files or load the sample workspace to inspect documents.")
        else:
            doc_rows = [
                {
                    "Document": d.filename,
                    "Type": d.file_type,
                    "Pages / Sections": d.section_count,
                    "Words": d.total_words,
                    "Characters": d.total_chars,
                    "SHA-256 Prefix": d.file_hash,
                }
                for d in parsed_docs
            ]
            st.subheader("Indexed Documents")
            st.dataframe(pd.DataFrame(doc_rows), use_container_width=True, hide_index=True)

            retriever: HybridRetriever | None = st.session_state.retriever
            if retriever:
                keywords = retriever.extract_top_keywords(limit=12)
                if keywords:
                    st.subheader("Top Extracted Keywords")
                    kw_df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"]).set_index("Keyword")
                    st.bar_chart(kw_df)

            st.subheader("Chunk Inspector")
            filter_text = st.text_input("Filter chunks by keyword or source...", value="")
            filtered_chunks = [
                c
                for c in chunks
                if not filter_text.strip()
                or filter_text.lower() in c.text.lower()
                or filter_text.lower() in c.source.lower()
                or filter_text.lower() in c.page_or_section.lower()
            ]
            st.caption(f"Showing {min(len(filtered_chunks), 30)} of {len(filtered_chunks)} matching chunks")
            for chunk in filtered_chunks[:30]:
                with st.expander(f"{chunk.source} · {chunk.page_or_section} ({chunk.word_count} words)"):
                    st.write(chunk.text)


if __name__ == "__main__":
    main()
