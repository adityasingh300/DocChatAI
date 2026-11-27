"""Answer synthesis, LLM provider routing, summarization, and chat export utilities."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence

from .document_processor import DocumentChunk
from .retriever import RetrievedChunk, tokenize

PROVIDER_LOCAL = "Local Smart Extractive (Offline)"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_OPENAI = "OpenAI / Compatible API"
PROVIDER_HUGGINGFACE = "HuggingFace Local Seq2Seq"

ALL_PROVIDERS = [
    PROVIDER_LOCAL,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_HUGGINGFACE,
]

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "llama3.2",
]

HF_MODELS = [
    "google/flan-t5-base",
    "google/flan-t5-small",
    "MBZUAI/LaMini-T5-738M",
]


@dataclass(frozen=True)
class AnswerResult:
    """Structured response produced by the RAG engine."""

    answer: str
    provider_used: str
    model_used: str
    citations: list[RetrievedChunk]
    fallback_notice: str | None = None


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def generate_local_extractive_answer(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    max_sentences: int = 4,
) -> str:
    """Synthesize a grounded, citation-backed answer offline from retrieved chunks."""
    if not retrieved:
        return "I couldn't find any relevant passages in the uploaded documents for that question."

    has_signal = any(r.tfidf_score > 0.01 or r.bm25_score > 0.01 for r in retrieved)
    if not has_signal:
        top = retrieved[0].chunk
        return (
            "I could not find a strong match for that query in your documents. "
            f"The closest section was **{top.source} ({top.page_or_section})**, "
            "so you may want to rephrase your question with keywords from the file."
        )

    query_terms = set(tokenize(query, remove_stopwords=True) or tokenize(query, remove_stopwords=False))
    candidate_sentences: list[tuple[float, str, DocumentChunk]] = []
    seen_sentences: set[str] = set()

    for rank_idx, item in enumerate(retrieved):
        sentences = _split_sentences(item.chunk.text)
        if not sentences:
            sentences = [item.chunk.text.strip()]
        for sent in sentences:
            norm = sent.lower()
            if norm in seen_sentences:
                continue
            seen_sentences.add(norm)
            sent_terms = set(tokenize(sent, remove_stopwords=True))
            overlap = len(query_terms & sent_terms)
            coverage = overlap / max(1, len(query_terms))
            chunk_bonus = max(0.0, 1.0 - (rank_idx * 0.15)) * (item.tfidf_score + item.bm25_score + 0.1)
            sent_score = (coverage * 2.0) + chunk_bonus
            candidate_sentences.append((sent_score, sent, item.chunk))

    candidate_sentences.sort(key=lambda x: x[0], reverse=True)
    selected = candidate_sentences[:max_sentences]

    if not selected:
        top = retrieved[0].chunk
        return f"From **{top.source} ({top.page_or_section})**:\n\n{top.text}"

    lines = ["Based on your uploaded documents:\n"]
    for _, sentence, chunk in selected:
        lines.append(f"- {sentence} *[{chunk.source} · {chunk.page_or_section}]*")
    return "\n".join(lines)


def _format_context_block(retrieved: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(f"[Source {idx}: {c.source} | {c.page_or_section}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def _format_history_block(chat_history: Sequence[Mapping[str, str]], max_turns: int = 4) -> str:
    recent = list(chat_history)[-max_turns * 2 :]
    if not recent:
        return "No prior conversation."
    formatted = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "").strip()
        if content:
            formatted.append(f"{role}: {content[:500]}")
    return "\n".join(formatted)


def _build_rag_prompt(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    chat_history: Sequence[Mapping[str, str]],
) -> str:
    context = _format_context_block(retrieved)
    history = _format_history_block(chat_history)
    return (
        "You are DocChatAI, an accurate document assistant. Answer the user's question "
        "strictly using the provided document excerpts. Cite sources inline like [Source 1]. "
        "If the documents do not contain the answer, state clearly what is missing.\n\n"
        f"Conversation History:\n{history}\n\n"
        f"Retrieved Excerpts:\n{context}\n\n"
        f"User Question: {query}\n\n"
        "Answer:"
    )


def _call_gemini(prompt: str, model: str, api_key: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text.strip()


def _call_openai_compatible(
    prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    base_url: str | None = None,
) -> str:
    from openai import OpenAI

    kwargs = {"api_key": api_key or "ollama"}
    if base_url and base_url.strip():
        kwargs["base_url"] = base_url.strip()

    client = OpenAI(**kwargs)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {
                "role": "system",
                "content": "You are DocChatAI, a grounded document assistant. Only use provided excerpts and cite sources inline.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI-compatible endpoint returned an empty response.")
    return content.strip()


def _call_huggingface_local(prompt: str, model: str, temperature: float) -> str:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model)
    seq2seq_model = AutoModelForSeq2SeqLM.from_pretrained(
        model,
        device_map=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    pipe = pipeline(
        "text2text-generation",
        model=seq2seq_model,
        tokenizer=tokenizer,
        max_length=384,
        do_sample=temperature > 0,
        temperature=max(temperature, 0.01),
    )
    output = pipe(prompt)
    if not output or "generated_text" not in output[0]:
        raise RuntimeError("HuggingFace pipeline returned no generated text.")
    return output[0]["generated_text"].strip()


def generate_answer(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    provider: str = PROVIDER_LOCAL,
    model: str = "local-extractive-v1",
    api_key: str = "",
    base_url: str = "",
    temperature: float = 0.2,
    chat_history: Sequence[Mapping[str, str]] = (),
) -> AnswerResult:
    """Generate a grounded answer using the chosen provider with safe offline fallback."""
    if not retrieved:
        return AnswerResult(
            answer="Please upload and index at least one document before asking questions.",
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=[],
        )

    if provider == PROVIDER_LOCAL:
        answer = generate_local_extractive_answer(query, retrieved)
        return AnswerResult(
            answer=answer,
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=list(retrieved),
        )

    prompt = _build_rag_prompt(query, retrieved, chat_history)

    if provider == PROVIDER_GEMINI:
        resolved_key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            fallback = generate_local_extractive_answer(query, retrieved)
            return AnswerResult(
                answer=fallback,
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice="No Gemini API key provided — answered using Local Smart Extractive mode.",
            )
        try:
            text = _call_gemini(prompt, model, resolved_key, temperature)
            return AnswerResult(
                answer=text,
                provider_used=PROVIDER_GEMINI,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            fallback = generate_local_extractive_answer(query, retrieved)
            return AnswerResult(
                answer=fallback,
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"Gemini request failed ({exc}); fell back to Local Smart Extractive mode.",
            )

    if provider == PROVIDER_OPENAI:
        resolved_key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        if not resolved_key and not base_url.strip():
            fallback = generate_local_extractive_answer(query, retrieved)
            return AnswerResult(
                answer=fallback,
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice="No OpenAI API key or custom base URL provided — answered using Local Smart Extractive mode.",
            )
        try:
            text = _call_openai_compatible(prompt, model, resolved_key, temperature, base_url)
            return AnswerResult(
                answer=text,
                provider_used=PROVIDER_OPENAI,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            fallback = generate_local_extractive_answer(query, retrieved)
            return AnswerResult(
                answer=fallback,
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"OpenAI-compatible request failed ({exc}); fell back to Local Smart Extractive mode.",
            )

    if provider == PROVIDER_HUGGINGFACE:
        try:
            text = _call_huggingface_local(prompt, model, temperature)
            return AnswerResult(
                answer=text,
                provider_used=PROVIDER_HUGGINGFACE,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            fallback = generate_local_extractive_answer(query, retrieved)
            return AnswerResult(
                answer=fallback,
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"HuggingFace local model unavailable ({exc}); fell back to Local Smart Extractive mode.",
            )

    fallback = generate_local_extractive_answer(query, retrieved)
    return AnswerResult(
        answer=fallback,
        provider_used=PROVIDER_LOCAL,
        model_used="local-extractive-v1",
        citations=list(retrieved),
    )


def summarize_chunks(
    chunks: Sequence[DocumentChunk],
    provider: str = PROVIDER_LOCAL,
    model: str = "local-extractive-v1",
    api_key: str = "",
    base_url: str = "",
) -> AnswerResult:
    """Create a concise executive summary across the indexed documents."""
    if not chunks:
        return AnswerResult(
            answer="No documents indexed to summarize.",
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=[],
        )

    # Sample evenly across chunks so long documents are represented from start to end
    sample_count = min(6, len(chunks))
    step = max(1, len(chunks) // sample_count)
    sampled_chunks = [chunks[i] for i in range(0, len(chunks), step)][:sample_count]
    pseudo_retrieved = [
        RetrievedChunk(chunk=c, score=1.0, tfidf_score=1.0, bm25_score=1.0)
        for c in sampled_chunks
    ]

    if provider == PROVIDER_LOCAL:
        sources = sorted({c.source for c in chunks})
        total_words = sum(c.word_count for c in chunks)
        highlights: list[str] = []
        for rc in pseudo_retrieved:
            sents = _split_sentences(rc.chunk.text)
            if sents:
                highlights.append(f"- {sents[0]} *[{rc.chunk.source} · {rc.chunk.page_or_section}]*")
        summary = (
            f"### Executive Summary\n"
            f"- **Documents:** {len(sources)} ({', '.join(sources)})\n"
            f"- **Indexed Size:** {len(chunks)} chunks (~{total_words:,} words)\n\n"
            f"**Key Highlights:**\n" + "\n".join(highlights)
        )
        return AnswerResult(
            answer=summary,
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=pseudo_retrieved,
        )

    return generate_answer(
        query="Provide a structured executive summary with key bullet points covering the uploaded documents.",
        retrieved=pseudo_retrieved,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.2,
    )


def suggest_questions(chunks: Sequence[DocumentChunk], max_questions: int = 4) -> list[str]:
    """Generate helpful starter questions grounded in document topics and headings."""
    if not chunks:
        return []

    sources = list(dict.fromkeys(c.source for c in chunks))
    token_counts: Counter[str] = Counter()
    for chunk in chunks[:20]:
        token_counts.update(t for t in tokenize(chunk.text, remove_stopwords=True) if len(t) >= 4)

    top_topics = [term for term, _ in token_counts.most_common(6)]
    suggestions: list[str] = [
        f"Summarize the key points in {sources[0]}" if len(sources) == 1 else "Summarize the main points across all uploaded documents"
    ]
    if top_topics:
        suggestions.append(f"What do the documents say about {top_topics[0]}?")
    if len(top_topics) >= 2:
        suggestions.append(f"How are {top_topics[0]} and {top_topics[1]} described or connected?")
    if len(sources) > 1:
        suggestions.append(f"Compare the information in {sources[0]} and {sources[1]}")
    elif len(top_topics) >= 3:
        suggestions.append(f"List any metrics, steps, or requirements related to {top_topics[2]}")

    return suggestions[:max_questions]


def export_chat_markdown(messages: Sequence[Mapping[str, object]], doc_names: Sequence[str]) -> str:
    """Format the conversation transcript as clean Markdown."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# DocChatAI Conversation Export",
        f"- **Exported:** {timestamp}",
        f"- **Documents:** {', '.join(doc_names) if doc_names else 'None'}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "DocChatAI"
        lines.append(f"### {role}")
        lines.append(str(msg.get("content", "")).strip())
        lines.append("")
    return "\n".join(lines)


def export_chat_json(messages: Sequence[Mapping[str, object]], doc_names: Sequence[str]) -> str:
    """Serialize conversation messages and metadata as formatted JSON."""
    serializable_messages = []
    for msg in messages:
        entry = {
            "role": msg.get("role"),
            "content": msg.get("content"),
        }
        if msg.get("meta"):
            entry["meta"] = msg["meta"]
        serializable_messages.append(entry)

    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "documents": list(doc_names),
        "messages": serializable_messages,
    }
    return json.dumps(payload, indent=2)
