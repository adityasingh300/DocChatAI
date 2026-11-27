# 📄 DocChatAI — Intelligent Multi-Document Hybrid RAG Workspace

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Hybrid_RAG-BM25_%2B_TF--IDF-38BDF8?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gemini_&_OpenAI-4285F4?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <strong>DocChatAI</strong> is a modern, modular Retrieval-Augmented Generation (RAG) document assistant built with Python and Streamlit. Upload multiple PDF, Word (<code>.docx</code>), Markdown, TXT, or CSV files, search across them with a Hybrid BM25 + TF-IDF Reciprocal Rank Fusion engine, and get citation-backed answers completely offline or powered by Google Gemini, OpenAI, or local Ollama/HuggingFace models.
</p>

---

## ✨ Key Features

- **Multi-Format, Multi-Document Ingestion:** Upload and chat across multiple `.pdf`, `.docx`, `.md`, `.txt`, and `.csv` files simultaneously with automatic SHA-256 content deduplication.
- **Page & Section-Aware Parsing:** Extracts per-page PDF text (`pypdf` with `pdfplumber` fallback), Word headings and tables (`python-docx`), Markdown sections, and structured CSV row batches.
- **Hybrid Retrieval Engine (`BM25 + TF-IDF + RRF`):** Combines sublinear TF-IDF cosine similarity (unigrams & bigrams) with lexical BM25 scoring using Reciprocal Rank Fusion for high precision on both exact entities and conceptual queries.
- **Offline-First + Flexible AI Backends:**
  - **Local Smart Extractive Mode (Default):** Synthesizes grounded, sentence-cited answers completely offline with zero API keys or heavy downloads.
  - **Google Gemini (`google-genai`):** Connect `gemini-2.5-flash` or `gemini-2.5-pro` via API key with automatic fallback if unreachable.
  - **OpenAI / Ollama Compatible:** Use OpenAI models or local endpoints like Ollama (`http://localhost:11434/v1`).
  - **HuggingFace Local Seq2Seq (Optional):** Supports `flan-t5` / `LaMini-T5` pipelines when `transformers` and `torch` are installed.
- **Verifiable Citations & Document Explorer:** Every response includes expandable source passages with filename, page/section label, and fused relevance scores—plus an Explorer tab with document metrics, top keyword charts, and a searchable chunk inspector.
- **One-Click Productivity Tools:** Instant **Load Sample** workspace, **Executive Summary** generator, smart **Suggested Questions**, conversation context memory, and **Markdown / JSON** transcript exports.

---

## 🏗️ Project Structure

```text
DocChatAI/
├── .streamlit/
│   └── config.toml                 # Dark glassmorphism Streamlit theme
├── src/
│   ├── __init__.py
│   ├── document_processor.py       # Multi-format parsers, sentence-aware chunker & sample docs
│   ├── retriever.py                # Hybrid BM25 + TF-IDF + Reciprocal Rank Fusion retriever
│   └── llm_engine.py               # Local, Gemini, OpenAI/Ollama, HF backends, summary & exports
├── tests/
│   └── test_docchatai.py           # Unit, integration, mock LLM & Streamlit AppTest suite
├── app.py                          # Streamlit multi-tab chat workspace & explorer UI
├── .env.example                    # Optional API key environment template
├── .gitignore
├── LICENSE                         # MIT License
└── requirements.txt
```

---

## 💻 Getting Started (Developers)

### Prerequisites

- **Python** `>= 3.11`
- **pip** or **uv**

### Step 1 — Clone the Repository

```bash
git clone https://github.com/adityasingh300/DocChatAI.git
cd DocChatAI
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

*(Optional)* Configure API keys in your environment if you want to use cloud LLMs:

```bash
cp .env.example .env
# Add GEMINI_API_KEY or OPENAI_API_KEY
```

### Step 3 — Run Tests

```bash
pytest -v
```

### Step 4 — Launch the App

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`. Click **Load Sample** in the sidebar to test the full RAG workspace immediately without uploading any files.

---

## 👨‍💻 Author

**Aditya Kumar**  
🐙 GitHub: [@adityasingh300](https://github.com/adityasingh300)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<p align="center">Made with ❤️ by Aditya Kumar</p>
