# 🎓 Placement Preparation RAG Assistant
### Powered by **Endee Vector Database** · LangChain · Groq LLM · SentenceTransformers · Streamlit

---

## 📌 Problem Statement

Students preparing for campus placements deal with large amounts of study material — PDFs covering Data Structures, Algorithms, OOP, DBMS, Computer Networks, HR questions, and Aptitude. Searching through these manually is time-consuming.

This application lets students **upload their PDFs and ask natural-language questions**. The system retrieves the most relevant content and generates a precise AI-powered answer using Retrieval-Augmented Generation (RAG).

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Streamlit Frontend (app.py)            │
│   Upload PDFs  ──►  Ingest Pipeline  ──►  Ask Questions  │
└────────────────────────────┬─────────────────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │         Ingestion Pipeline           │
          │  PDF → Text → Chunks → Embeddings   │
          │       (ingest.py + utils.py)         │
          └──────────────────┬──────────────────┘
                             │  store
          ┌──────────────────▼──────────────────┐
          │       Endee Vector Database          │
          │  (endee_vectordb.py + JSON index)    │
          │  Cosine Similarity Semantic Search   │
          └──────────────────┬──────────────────┘
                             │  retrieve top-k chunks
          ┌──────────────────▼──────────────────┐
          │         RAG Query Pipeline           │
          │  Question → Embed → Search → LLM    │
          │          (query.py)                  │
          └──────────────────┬──────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │    OpenAI GPT-3.5 (via LangChain)   │
          │    Generates answer from context     │
          └─────────────────────────────────────┘
```

---

## 🗄️ How Endee Vector Database is Used

**Endee Vector DB** (`endee_vectordb.py`) is a lightweight, file-backed vector store built from scratch:

| Feature | Detail |
|---|---|
| **Storage** | All chunks + embeddings saved in `data/endee_index.json` |
| **Embeddings** | 384-dim vectors from `all-MiniLM-L6-v2` (SentenceTransformers) |
| **Similarity** | Cosine similarity computed with NumPy |
| **Persistence** | Survives across sessions — ingest once, query many times |
| **No server** | Pure Python + JSON — no database server required |

### Workflow:
1. **Ingest**: PDF text is chunked → embedded → stored in Endee DB (`add_documents`)
2. **Query**: User question is embedded → Endee searches by cosine similarity → top-K chunks returned (`similarity_search`)
3. **Generate**: Retrieved chunks + question are sent to OpenAI LLM via LangChain → answer returned

---

## 📁 Project Structure

```
placement-rag/
│
├── app.py                  # Streamlit UI
├── ingest.py               # PDF loading + Endee ingestion pipeline
├── query.py                # RAG query pipeline (Endee search + LLM)
├── endee_vectordb.py       # Endee Vector Database implementation
├── utils.py                # Shared utilities (embeddings, chunking, env)
├── create_sample_pdf.py    # Generates a demo placement PDF
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── data/
│   ├── sample.pdf          # Generated sample PDF (after running create_sample_pdf.py)
│   └── endee_index.json    # Auto-created Endee DB index (after ingestion)
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- VS Code (recommended)

### 2. Clone / Open the project
```powershell
cd "placement-rag"
```

### 3. Create and activate a virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies
```powershell
pip install -r requirements.txt
```

### 5. Configure environment variables
```powershell
copy .env.example .env
```
Edit `.env` and replace `sk-your-openai-api-key-here` with your actual OpenAI API key.

### 6. Generate a sample PDF (optional but recommended for testing)
```powershell
pip install reportlab
python create_sample_pdf.py
```

### 7. Ingest documents
```powershell
# Ingest all PDFs in the data/ folder
python ingest.py --pdf data/

# Or ingest a specific PDF
python ingest.py --pdf data/sample.pdf

# Ingest and clear the old index first
python ingest.py --pdf data/ --clear
```

### 8. Start the application
```powershell
streamlit run app.py
```

Open your browser to `http://localhost:8501`

---

## 💡 Example Usage

### Via Streamlit UI
1. Open `http://localhost:8501`
2. Upload a placement PDF from the sidebar
3. Click **"⚙️ Ingest PDFs into Endee DB"**
4. Type your question: *"What is dynamic programming?"*
5. Click **"🔍 Ask"** → View the AI answer + source chunks

### Via CLI
```powershell
# Ask a question from the terminal
python query.py "What is dynamic programming?"

# More examples
python query.py "Explain the SOLID principles"
python query.py "What are common HR interview questions?"
python query.py "Explain binary search tree operations"
```

---

## 🛠️ Commands Summary

| Task | Command |
|---|---|
| Install dependencies | `pip install -r requirements.txt` |
| Generate sample PDF | `python create_sample_pdf.py` |
| Ingest PDFs | `python ingest.py --pdf data/` |
| Ingest + clear old data | `python ingest.py --pdf data/ --clear` |
| Start web app | `streamlit run app.py` |
| Ask via CLI | `python query.py "your question"` |

---

## 🔒 Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key (required) |

Store these in `.env` (never commit to git).

---

## 📦 Tech Stack

| Component | Library |
|---|---|
| Frontend | Streamlit |
| Vector Database | Endee (custom, `endee_vectordb.py`) |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` |
| LLM | OpenAI GPT-3.5-turbo |
| LLM Orchestration | LangChain |
| PDF Parsing | PyMuPDF (fitz) |
| Similarity Search | NumPy cosine similarity |
| Env Management | python-dotenv |

---

## 📝 Notes

- The Endee Vector DB index is stored at `data/endee_index.json` — you can delete this file to start fresh.
- Embeddings are generated locally using SentenceTransformers (no API key needed for embeddings).
- Only OpenAI API calls incur costs — retrieval and embedding are free.
- You can swap GPT-3.5-turbo for GPT-4 by changing the `model` parameter in `query.py`.
