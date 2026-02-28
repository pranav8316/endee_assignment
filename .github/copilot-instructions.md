# Copilot Instructions — Placement Preparation RAG Assistant

## Project Overview
Python RAG (Retrieval-Augmented Generation) application for placement preparation.
Uses a custom **Endee Vector Database** (`endee_vectordb.py`) for semantic search.

## Tech Stack
- **Python 3.9+** (use `Optional[X]` not `X | None` for type hints — Python 3.9 compat)
- **Streamlit** — frontend (`app.py`)
- **Endee Vector DB** — custom JSON-backed vector store (`endee_vectordb.py`)
- **SentenceTransformers** `all-MiniLM-L6-v2` — local embeddings (`utils.py`)
- **LangChain + OpenAI** — LLM orchestration (`query.py`)
- **PyMuPDF (fitz)** — PDF parsing (`ingest.py`)

## Key Files
| File | Purpose |
|---|---|
| `endee_vectordb.py` | Custom vector DB — cosine similarity over JSON index |
| `utils.py` | Embedding model, text chunking, env helpers |
| `ingest.py` | PDF → text → chunks → embeddings → Endee DB |
| `query.py` | Question → Endee search → LLM → answer |
| `app.py` | Streamlit UI |
| `create_sample_pdf.py` | Generates demo placement PDF |

## Important Notes
- `langchain_core/utils/uuid.py` is patched to avoid `uuid-utils` DLL issue on Python 3.9/Windows
- `greenlet==3.1.1` must use `--only-binary=:all:` on Windows to avoid C++ build tools
- API key goes in `.env` file as `OPENAI_API_KEY=sk-...`
- Endee DB index is at `data/endee_index.json` — delete to reset

## Commands
```powershell
python ingest.py --pdf data/        # Ingest PDFs
streamlit run app.py                # Start app
python query.py "your question"     # CLI query
```
