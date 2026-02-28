"""
app.py
------
Streamlit frontend for the Placement Preparation RAG Assistant.

Features:
  - Upload one or more placement PDF files directly from the browser.
  - Automatically ingest uploaded PDFs into the Endee Vector Database.
  - Type a question and receive an AI-generated answer backed by your documents.
  - View the source chunks retrieved from Endee (expandable section).
  - Clear the database to start fresh.

Run:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st

from ingest import ingest_pdfs
from query import ask_question
from endee_vectordb import EndeeVectorDB

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Placement Preparation AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENDEE_INDEX_PATH = "data/endee_index.json"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/graduation-cap.png",
        width=80,
    )
    st.title("📚 Placement RAG")
    st.markdown("---")

    # ── Database status ───────────────────────────────────────────────────
    try:
        db = EndeeVectorDB()
        db_chunk_count = len(db)
        st.metric("📦 Chunks in Endee DB", db_chunk_count)
    except Exception as _db_err:
        st.error(f"⚠️ Cannot connect to Endee server: {_db_err}")
        st.info("Start the Endee server with Docker:\n```\ndocker run -d -p 8080:8080 endeeio/endee-server:latest\n```")

    st.markdown("---")

    # ── File Upload ────────────────────────────────────────────────────────
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or Word file(s)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Upload text PDFs, scanned PDFs, or Word (.docx) files. Scanned PDFs are processed with OCR automatically.",
    )

    clear_before_ingest = st.checkbox(
        "🗑️ Clear existing index before ingesting",
        value=False,
        help="Enable this to replace old documents instead of adding to them.",
    )

    ingest_btn = st.button("⚙️ Ingest Documents into Endee DB", use_container_width=True)

    st.markdown("---")

    # ── Clear DB ──────────────────────────────────────────────────────────
    if st.button("🧹 Clear Entire Database", use_container_width=True):
        try:
            _clear_db = EndeeVectorDB()
            _clear_db.clear()
            st.success("Endee database cleared.")
            st.rerun()
        except Exception as _e:
            st.error(f"Clear failed: {_e}")

    st.markdown("---")
    st.caption("Powered by Endee Vector DB · LangChain · Groq · SentenceTransformers")

    # ── OCR Status ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 OCR Status (Scanned PDFs)")
    import shutil, os as _os
    tesseract_cmd = _os.getenv("TESSERACT_CMD", "")
    tesseract_found = shutil.which("tesseract") or (tesseract_cmd and _os.path.exists(tesseract_cmd))
    if tesseract_found:
        st.success("✅ Tesseract OCR is installed — scanned PDFs supported!")
    else:
        st.warning(
            "⚠️ Tesseract OCR **not found**.\n\n"
            "Text PDFs and Word files work fine.\n\n"
            "For scanned PDFs, install Tesseract:\n"
            "[Download here](https://github.com/UB-Mannheim/tesseract/wiki)"
        )


# ---------------------------------------------------------------------------
# Ingestion logic (triggered by sidebar button)
# ---------------------------------------------------------------------------
if ingest_btn:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF or Word file before ingesting.")
    else:
        # Save uploads to a temp directory, then ingest
        with tempfile.TemporaryDirectory() as tmpdir:
            file_paths = []
            for uf in uploaded_files:
                save_path = os.path.join(tmpdir, uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getbuffer())
                file_paths.append(save_path)

            with st.spinner(f"Processing {len(file_paths)} file(s) … scanned PDFs may take a moment for OCR …"):
                try:
                    result = ingest_pdfs(file_paths, clear_existing=clear_before_ingest)

                    if result["total_chunks"] > 0:
                        st.sidebar.success(
                            f"✅ {result['files_processed']} file(s) ingested — "
                            f"{result['total_chunks']} chunks stored in Endee DB."
                        )
                    else:
                        st.sidebar.error("❌ No text could be extracted from the uploaded files.")

                    # Show any per-file warnings
                    for w in result.get("warnings", []):
                        st.sidebar.warning(f"⚠️ {w}")

                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"Ingestion failed: {exc}")


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("🎓 Placement Preparation AI Assistant")
st.markdown(
    """
    **Welcome!** Upload your placement preparation documents using the sidebar, then ask any question below.  
    Supports **text PDFs**, **scanned/image PDFs** (OCR), and **Word (.docx)** files.  
    The AI retrieves the most relevant content from your documents using the 
    **Endee Vector Database** and generates a precise answer.
    """
)
st.markdown("---")

# ── Question input ─────────────────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    question = st.text_input(
        "💬 Ask a placement question:",
        placeholder="e.g. What is dynamic programming? How to answer HR questions?",
    )
with col2:
    ask_btn = st.button("🔍 Ask", use_container_width=True)

# ── Answer generation ──────────────────────────────────────────────────────
if ask_btn or (question and st.session_state.get("last_question") != question):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        st.session_state["last_question"] = question

        # Check DB is populated
        try:
            db_check = EndeeVectorDB()
            db_is_empty = (len(db_check) == 0)
        except Exception:
            db_is_empty = True
        if db_is_empty:
            st.error(
                "⚠️ The Endee database is empty. "
                "Please upload and ingest PDFs first using the sidebar."
            )
        else:
            with st.spinner("🔎 Searching Endee DB and generating answer …"):
                try:
                    answer, source_docs = ask_question(question)

                    # ── Answer card ────────────────────────────────────────
                    st.markdown("### 🤖 AI Answer")
                    st.success(answer)

                    # ── Sources expander ───────────────────────────────────
                    with st.expander("📄 View retrieved source chunks from Endee DB"):
                        for i, doc in enumerate(source_docs, start=1):
                            source = doc["metadata"].get("source", "Unknown")
                            score  = doc["score"]
                            st.markdown(
                                f"**Chunk {i}** · Source: `{source}` · "
                                f"Similarity Score: `{score:.4f}`"
                            )
                            st.text_area(
                                label=f"chunk_{i}",
                                value=doc["text"],
                                height=120,
                                label_visibility="collapsed",
                            )
                            st.markdown("---")

                except RuntimeError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"An error occurred: {exc}")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:grey; font-size:0.85rem;'>"
    "Placement Preparation RAG Assistant — "
    "Endee Vector DB · LangChain · OpenAI GPT-3.5 · SentenceTransformers"
    "</div>",
    unsafe_allow_html=True,
)
