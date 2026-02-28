"""
query.py
--------
RAG (Retrieval-Augmented Generation) query pipeline.

Steps performed for each user question:
  1. Generate an embedding for the question using SentenceTransformers.
  2. Perform semantic search against the Endee Vector Database.
  3. Build a prompt from the retrieved context chunks.
  4. Call the Groq LLM (via LangChain) to generate an answer.
  5. Return the answer + the source documents used.

Can be used as a module (imported by app.py) or run directly from the CLI.
"""

import os
from typing import List, Dict, Tuple, Any

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from endee_vectordb import EndeeVectorDB
from utils import generate_embeddings, get_groq_api_key

# Number of context chunks to retrieve from Endee
TOP_K_RESULTS = 8

# System prompt that shapes the LLM's behaviour
SYSTEM_PROMPT = """You are a strict Placement Preparation Assistant.

You ONLY answer questions using the context provided from the user's uploaded PDF documents.

Rules:
- Answer ONLY from the provided context chunks below.
- Do NOT use any outside knowledge or make anything up.
- If the answer is clearly present in the context, give a detailed, well-structured answer.
- If the answer is NOT found in the context, respond with EXACTLY:
  "This topic is not covered in your uploaded documents. Please upload a PDF that contains information about this topic."
- Use bullet points or numbered lists where helpful.
- Do not guess or infer beyond what is written in the context.
"""


# ---------------------------------------------------------------------------
# Context retrieval
# ---------------------------------------------------------------------------

def retrieve_context(
    question: str,
    top_k: int = TOP_K_RESULTS,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Embed the question and fetch the most relevant chunks from Endee DB.

    Parameters
    ----------
    question : user's natural-language question
    top_k    : number of top chunks to retrieve

    Returns
    -------
    (context_texts, source_docs)
      - context_texts : list of raw text strings used as context
      - source_docs   : list of dicts with "text", "metadata", "score"
    """
    db = EndeeVectorDB()

    if len(db) == 0:
        raise RuntimeError(
            "The Endee Vector Database is empty. "
            "Please run 'python ingest.py' first to ingest your PDFs."
        )

    # Generate query embedding (single item list → single embedding)
    query_embedding = generate_embeddings([question])[0]

    # Semantic search via Endee
    results = db.similarity_search(query_embedding, top_k=top_k)

    context_texts = [r["text"] for r in results]
    return context_texts, results


# ---------------------------------------------------------------------------
# LLM answer generation
# ---------------------------------------------------------------------------

def generate_answer(question: str, context_texts: List[str]) -> str:
    """
    Build a RAG prompt from the retrieved context and call the OpenAI LLM.

    Parameters
    ----------
    question      : the user's original question
    context_texts : list of relevant text chunks retrieved from Endee DB

    Returns
    -------
    The LLM-generated answer as a string.
    """
    api_key = get_groq_api_key()

    # Combine context chunks into a single block
    context_block = "\n\n---\n\n".join(
        [f"[Chunk {i+1}]\n{text}" for i, text in enumerate(context_texts)]
    )

    # Build the user message
    user_message = (
        f"Here are the relevant chunks extracted from the user's uploaded PDF documents:\n\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        f"Answer STRICTLY using only the context above. Do NOT use outside knowledge."
        f"\n\nAnswer:"
    )

    # Initialise LangChain's ChatGroq wrapper
    # llama-3.3-70b-versatile is Groq's fast, free-tier capable model
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        groq_api_key=api_key,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = llm.invoke(messages)
    return response.content.strip()


# ---------------------------------------------------------------------------
# Main RAG pipeline (used by app.py and CLI)
# ---------------------------------------------------------------------------

def ask_question(question: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    End-to-end RAG pipeline: question → context retrieval → LLM answer.

    Parameters
    ----------
    question : user's natural-language question

    Returns
    -------
    (answer, source_docs)
      - answer      : LLM-generated answer string
      - source_docs : retrieved chunks with scores (for display / debugging)
    """
    if not question.strip():
        return "Please enter a valid question.", []

    print(f"\n[query] Question: {question}")

    # Step 1 — Retrieve relevant context from Endee
    print("[query] Retrieving context from Endee Vector DB …")
    context_texts, source_docs = retrieve_context(question)
    print(f"[query] Retrieved {len(context_texts)} context chunks.")

    # Step 2 — Generate answer using OpenAI via LangChain
    print("[query] Generating answer with LLM …")
    answer = generate_answer(question, context_texts)
    print("[query] Answer generated.")

    return answer, source_docs


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python query.py \"Your question here\"")
        sys.exit(1)

    user_question = " ".join(sys.argv[1:])
    try:
        answer, docs = ask_question(user_question)
        print("\n" + "=" * 60)
        print("ANSWER:")
        print("=" * 60)
        print(answer)
        print("\n" + "=" * 60)
        print("SOURCES USED:")
        print("=" * 60)
        for i, doc in enumerate(docs, start=1):
            print(f"\n[{i}] Score: {doc['score']:.4f} | Source: {doc['metadata'].get('source', 'N/A')}")
            print(doc["text"][:200], "…")
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
