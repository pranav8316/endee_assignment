"""
utils.py
--------
Shared utility functions used across ingest.py, query.py, and app.py.

Responsibilities:
  - Loading environment variables (.env support via python-dotenv)
  - Initialising the SentenceTransformer embedding model (cached)
  - Generating embeddings for a list of strings
  - Splitting raw text into overlapping chunks
"""

import os
from typing import List, Optional
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Load environment variables from .env (if present)
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Embedding model (loaded once, reused everywhere)
# ---------------------------------------------------------------------------
# "all-MiniLM-L6-v2" is a fast, lightweight model that produces
# 384-dimensional embeddings and performs well on semantic similarity tasks.
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_embedding_model: Optional[SentenceTransformer] = None   # lazy singleton


def get_embedding_model() -> SentenceTransformer:
    """Return (and lazily initialise) the shared SentenceTransformer model."""
    global _embedding_model
    if _embedding_model is None:
        print(f"[utils] Loading embedding model: {_EMBEDDING_MODEL_NAME} …")
        _embedding_model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
        print("[utils] Embedding model loaded.")
    return _embedding_model


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of text strings.

    Parameters
    ----------
    texts : list of raw strings to embed

    Returns
    -------
    List of float vectors (one per input text)
    """
    model = get_embedding_model()
    # encode() returns a numpy array; convert rows to plain Python lists
    # so they can be JSON-serialised by EndeeVectorDB.
    vectors = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return [vec.tolist() for vec in vectors]


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def split_text_into_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[str]:
    """
    Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Overlap ensures that context at chunk boundaries is not lost.

    Parameters
    ----------
    text          : full document text
    chunk_size    : target character length of each chunk
    chunk_overlap : number of characters shared between consecutive chunks

    Returns
    -------
    List of text chunks (strings)
    """
    chunks: List[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:          # skip empty chunks (e.g. trailing whitespace)
            chunks.append(chunk)
        # Advance by (chunk_size - overlap) so consecutive chunks share *overlap* chars
        start += chunk_size - chunk_overlap

    return chunks


# ---------------------------------------------------------------------------
# Environment variable helper
# ---------------------------------------------------------------------------

def get_openai_api_key() -> str:
    """
    Return the OpenAI API key from the environment.

    Raises
    ------
    EnvironmentError if OPENAI_API_KEY is not set.
    """
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. "
            "Create a .env file in the project root with:\n"
            "  OPENAI_API_KEY=sk-..."
        )
    return key


def get_groq_api_key() -> str:
    """
    Return the Groq API key from the environment.

    Raises
    ------
    EnvironmentError if GROQ_API_KEY is not set.
    """
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Create a .env file in the project root with:\n"
            "  GROQ_API_KEY=gsk_..."
        )
    return key
