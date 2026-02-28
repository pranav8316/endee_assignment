"""
ingest.py
---------
Document ingestion pipeline for the Placement Preparation RAG Assistant.

Supported file types:
  - Text-based PDF  → extracted directly with PyMuPDF
  - Scanned/image PDF → OCR via Tesseract (pytesseract + pdf2image)
  - Word (.docx)    → extracted with python-docx

Pipeline:
  File → extract text → split chunks → embed → store in Endee Vector DB

NOTE: Tesseract OCR must be installed on the system for scanned PDFs.
  Windows: https://github.com/UB-Mannheim/tesseract/wiki
  Set the path in TESSERACT_CMD env variable if not in PATH.
"""

import os
import argparse
from typing import List

import fitz  # PyMuPDF

from endee_vectordb import EndeeVectorDB
from utils import generate_embeddings, split_text_into_chunks

# Minimum characters from PyMuPDF before falling back to OCR
OCR_FALLBACK_THRESHOLD = 100


# ---------------------------------------------------------------------------
# Text extraction — Text-based PDF
# ---------------------------------------------------------------------------

def _extract_text_pdf_native(pdf_path: str) -> str:
    """Extract text from a PDF using PyMuPDF (fast, works on text-based PDFs)."""
    doc = fitz.open(pdf_path)
    text = ""
    for page_num, page in enumerate(doc, start=1):
        text += f"\n--- Page {page_num} ---\n{page.get_text()}"
    doc.close()
    return text


# ---------------------------------------------------------------------------
# Text extraction — Scanned/image PDF via OCR
# ---------------------------------------------------------------------------

def _extract_text_pdf_ocr(pdf_path: str) -> str:
    """
    Extract text from a scanned/image PDF using Tesseract OCR.
    Converts each PDF page to an image, then runs OCR on it.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path

        # Allow overriding tesseract path via env variable
        tesseract_cmd = os.getenv("TESSERACT_CMD", "")
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        print(f"[ingest] 🔍 Running OCR on scanned PDF: '{os.path.basename(pdf_path)}'...")
        images = convert_from_path(pdf_path, dpi=300)
        text = ""
        for i, img in enumerate(images, start=1):
            page_text = pytesseract.image_to_string(img)
            text += f"\n--- Page {i} ---\n{page_text}"
            print(f"[ingest]   OCR page {i}/{len(images)} done.")
        return text

    except ImportError as e:
        raise ImportError(
            f"OCR dependencies missing: {e}\n"
            "Install with: pip install pytesseract pdf2image\n"
            "Also install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
        )
    except Exception as e:
        raise RuntimeError(f"OCR failed for '{pdf_path}': {e}")


# ---------------------------------------------------------------------------
# Text extraction — Word (.docx)
# ---------------------------------------------------------------------------

def _extract_text_docx(docx_path: str) -> str:
    """Extract text from a Word (.docx) file using python-docx."""
    try:
        from docx import Document
        doc = Document(docx_path)
        text = ""
        for i, para in enumerate(doc.paragraphs):
            if para.text.strip():
                text += para.text + "\n"
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text += cell.text + "\n"
        return text
    except ImportError:
        raise ImportError(
            "python-docx not installed. Run: pip install python-docx"
        )


# ---------------------------------------------------------------------------
# Smart dispatcher — auto-detects format and picks extraction method
# ---------------------------------------------------------------------------

def extract_text(file_path: str) -> str:
    """
    Automatically detect the file type and extract text using the best method.

    - .docx  → python-docx
    - .pdf   → PyMuPDF first; if < OCR_FALLBACK_THRESHOLD chars → Tesseract OCR
    - other  → raise ValueError
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".docx":
        print(f"[ingest] 📄 Word document detected: '{os.path.basename(file_path)}'")
        text = _extract_text_docx(file_path)
        print(f"[ingest] Extracted {len(text)} characters from Word file.")
        return text

    elif ext == ".pdf":
        # Try native text extraction first (fast)
        native_text = _extract_text_pdf_native(file_path)
        char_count = len(native_text.strip())
        print(f"[ingest] Native PDF extraction: {char_count} characters.")

        if char_count >= OCR_FALLBACK_THRESHOLD:
            # Good text-based PDF
            print(f"[ingest] ✅ Text-based PDF detected.")
            return native_text
        else:
            # Too little text → scanned/image PDF → use OCR
            print(f"[ingest] ⚠️  Scanned/image PDF detected (only {char_count} chars). Switching to OCR...")
            ocr_text = _extract_text_pdf_ocr(file_path)
            print(f"[ingest] OCR extracted {len(ocr_text)} characters.")
            return ocr_text

    else:
        raise ValueError(
            f"Unsupported file type: '{ext}'. Supported types: .pdf, .docx"
        )


# ---------------------------------------------------------------------------
# Collect file paths from input
# ---------------------------------------------------------------------------

def collect_file_paths(input_path: str) -> List[str]:
    """
    Return a list of supported file paths from a file path or directory.
    Supports .pdf and .docx files.
    """
    supported_exts = (".pdf", ".docx")
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.lower().endswith(supported_exts)
        ]
        if not files:
            print(f"[ingest] Warning: no supported files (.pdf/.docx) found in '{input_path}'.")
        return files
    else:
        raise ValueError(f"Input path is neither a file nor a directory: {input_path}")


# ---------------------------------------------------------------------------
# Core ingestion function
# ---------------------------------------------------------------------------

def ingest_pdfs(pdf_paths: List[str], clear_existing: bool = False) -> dict:
    """
    Full ingestion pipeline for any supported file type.

    Parameters
    ----------
    pdf_paths      : list of file paths (.pdf or .docx) to ingest
    clear_existing : if True, wipe the existing Endee index before ingesting

    Returns
    -------
    dict with keys: total_chunks, files_processed, warnings
    """
    db = EndeeVectorDB()

    if clear_existing:
        print("[ingest] Clearing existing Endee index …")
        db.clear()

    all_chunks: List[str] = []
    all_metadatas: List[dict] = []
    warnings: List[str] = []

    for file_path in pdf_paths:
        print(f"\n[ingest] Processing: {file_path}")
        try:
            raw_text = extract_text(file_path)
        except Exception as exc:
            msg = f"Could not extract text from '{os.path.basename(file_path)}': {exc}"
            print(f"[ingest] ERROR: {msg}")
            warnings.append(msg)
            continue

        if not raw_text.strip():
            msg = f"No text extracted from '{os.path.basename(file_path)}' — file may be empty or corrupted."
            print(f"[ingest] ⚠️  {msg}")
            warnings.append(msg)
            continue

        # Split into overlapping chunks
        chunks = split_text_into_chunks(raw_text, chunk_size=500, chunk_overlap=50)
        print(f"[ingest] Split into {len(chunks)} chunks.")

        metadatas = [{"source": os.path.basename(file_path)} for _ in chunks]
        all_chunks.extend(chunks)
        all_metadatas.extend(metadatas)

    if not all_chunks:
        print("[ingest] No chunks to embed. Exiting.")
        return {"total_chunks": 0, "files_processed": 0, "warnings": warnings}

    # Generate embeddings for all chunks in one batched call
    print(f"\n[ingest] Generating embeddings for {len(all_chunks)} chunks …")
    embeddings = generate_embeddings(all_chunks)

    db.add_documents(all_chunks, embeddings, all_metadatas)
    print(f"\n[ingest] ✅ Ingestion complete. {len(all_chunks)} chunks stored in Endee DB.")

    return {
        "total_chunks": len(all_chunks),
        "files_processed": len(pdf_paths) - len(warnings),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest PDF/DOCX documents into the Endee Vector Database."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default="data/",
        help="Path to a PDF/DOCX file or directory (default: data/).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear the existing Endee index before ingesting.",
    )
    args = parser.parse_args()

    file_paths = collect_file_paths(args.pdf)
    if file_paths:
        ingest_pdfs(file_paths, clear_existing=args.clear)
    else:
        print("[ingest] No supported files found. Nothing to ingest.")
