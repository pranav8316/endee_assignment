"""
endee_vectordb.py
-----------------
Endee Vector Database — wrapper around the official Endee Python SDK.

Endee (https://github.com/endee-io/endee) is a high-performance C++ vector
database with HNSW indexing. It runs as a server (via Docker) and exposes a
REST API on port 8080. This module uses the official `endee` Python SDK to:

  - Connect to the Endee server (localhost:8080 by default)
  - Create / reuse a named index (cosine similarity, INT8 precision)
  - Upsert document chunks with their embeddings and metadata
  - Query the index for the top-k most similar chunks

Requirements
------------
  1. Endee server running:
       docker run -d -p 8080:8080 -v endee-data:/data endeeio/endee-server:latest
  2. Python SDK:
       pip install endee

Environment variables (optional, set in .env):
  ENDEE_URL        - server URL (default: http://localhost:8080/api/v1)
  ENDEE_AUTH_TOKEN - auth token if server started with NDD_AUTH_TOKEN
"""

import os
import uuid
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from endee import Endee, Precision

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Index name inside the Endee server
ENDEE_INDEX_NAME = "placement_rag"

# Embedding dimension must match the model used (all-MiniLM-L6-v2 → 384)
EMBEDDING_DIM = 384


# ---------------------------------------------------------------------------
# EndeeVectorDB
# ---------------------------------------------------------------------------

class EndeeVectorDB:
    """
    Wrapper around the official Endee Python SDK for the RAG assistant.

    Uses the Endee server (running via Docker on localhost:8080) as the
    vector store. All vector operations (upsert / query / clear) go through
    the Endee REST API via the `endee` Python SDK.

    Usage
    -----
    db = EndeeVectorDB()
    db.add_documents(texts, embeddings, metadatas)
    results = db.similarity_search(query_embedding, top_k=5)
    """

    def __init__(self, index_name: str = ENDEE_INDEX_NAME):
        """
        Connect to the Endee server and ensure the named index exists.

        Parameters
        ----------
        index_name : str
            Name of the Endee index to use / create.
        """
        self.index_name = index_name

        # Resolve server URL and optional auth token from environment
        endee_url = os.getenv("ENDEE_URL", "")
        auth_token = os.getenv("ENDEE_AUTH_TOKEN", "")

        # Initialise SDK client
        if auth_token:
            self._client = Endee(auth_token)
        else:
            self._client = Endee()

        # Override the default base URL if one is configured
        if endee_url:
            self._client.set_base_url(endee_url)

        # Create the index if it does not already exist
        self._ensure_index()

        # Keep a reference to the index object for upsert / query
        self._index = self._client.get_index(name=self.index_name)
        print(f"[EndeeVectorDB] Connected to Endee server. Using index: '{self.index_name}'.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_index(self) -> None:
        """Create the Endee index if it does not already exist."""
        response = self._client.list_indexes()
        # list_indexes() returns either a list or a dict like {'indexes': [...]}
        if isinstance(response, dict):
            indexes_list = response.get("indexes", [])
        else:
            indexes_list = response
        existing_names = [
            idx if isinstance(idx, str) else idx.get("name", "")
            for idx in indexes_list
        ]
        if self.index_name not in existing_names:
            print(f"[EndeeVectorDB] Creating new index '{self.index_name}' "
                  f"(dim={EMBEDDING_DIM}, cosine, FLOAT32) …")
            self._client.create_index(
                name=self.index_name,
                dimension=EMBEDDING_DIM,
                space_type="cosine",
                precision=Precision.FLOAT32,
            )
            print(f"[EndeeVectorDB] Index '{self.index_name}' created.")
        else:
            print(f"[EndeeVectorDB] Index '{self.index_name}' already exists — reusing.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Upsert a batch of document chunks into the Endee index.

        Parameters
        ----------
        texts      : raw text of each chunk
        embeddings : pre-computed embedding vectors (must match len(texts))
        metadatas  : optional per-chunk metadata dicts (e.g. source file)
        """
        if len(texts) != len(embeddings):
            raise ValueError("len(texts) must equal len(embeddings).")

        if metadatas is None:
            metadatas = [{} for _ in texts]

        vectors = []
        for text, emb, meta in zip(texts, embeddings, metadatas):
            vec_id = str(uuid.uuid4())
            emb_list = emb if isinstance(emb, list) else emb.tolist()
            vectors.append({
                "id": vec_id,
                "vector": emb_list,
                "meta": {
                    "text": text,
                    **meta,
                },
            })

        # Upsert in batches of 500 to stay within Endee limits
        batch_size = 500
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i: i + batch_size]
            self._index.upsert(batch)
            print(f"[EndeeVectorDB] Upserted batch {i // batch_size + 1} "
                  f"({len(batch)} vectors).")

        print(f"[EndeeVectorDB] ✅ Added {len(texts)} document chunk(s) to Endee.")

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Query the Endee index for the top-k most similar chunks.

        Parameters
        ----------
        query_embedding : embedding of the user query
        top_k           : number of results to return

        Returns
        -------
        List of dicts, each with keys: "text", "metadata", "score"
        """
        emb_list = (
            query_embedding if isinstance(query_embedding, list)
            else query_embedding.tolist()
        )

        results = self._index.query(
            vector=emb_list,
            top_k=top_k,
            ef=128,
        )

        output = []
        for item in results:
            meta = item.get("meta", {})
            text = meta.pop("text", "")  # text was stored inside meta
            output.append({
                "text": text,
                "metadata": meta,
                "score": item.get("similarity", 0.0),
            })

        return output

    def count(self) -> int:
        """Return the number of vectors in the index via describe()."""
        try:
            info = self._index.describe()
            # describe() may return a dict with a 'count' or 'vector_count' key
            if isinstance(info, dict):
                return info.get("count", info.get("vector_count", 0))
        except Exception:
            pass
        return 0

    def clear(self) -> None:
        """Delete and recreate the Endee index (wipes all vectors)."""
        print(f"[EndeeVectorDB] Deleting index '{self.index_name}' …")
        self._client.delete_index(self.index_name)
        self._ensure_index()
        self._index = self._client.get_index(name=self.index_name)
        print("[EndeeVectorDB] Index cleared and recreated.")

    def __len__(self) -> int:
        return self.count()

    def __repr__(self) -> str:
        return f"EndeeVectorDB(index='{self.index_name}', server=Endee)"
