"""
Retriever + simple LLM answer generation
"""

from typing import List, Dict, Any
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

VECTOR_DIR = "vectorstore"
COLLECTION_NAME = "enterprise_docs"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def get_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=VECTOR_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

def retrieve(question: str, top_k: int = 4) -> List[Document]:
    vs = get_vectorstore()
    docs = vs.similarity_search(question, k=top_k)
    return docs

def format_context(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        source = d.metadata.get("source", "unknown")
        parts.append(f"[Source {i}: {source}]\n{d.page_content}")
    return "\n\n".join(parts)

def generate_answer(question: str, context: str) -> str:
    """
    Simple rule-based / template answer for demo without external LLM.
    In production replace with OpenAI / Anthropic / local LLM (Ollama, vLLM, etc.)
    """
    # Very lightweight extractive style answer
    prompt = f"""You are an enterprise assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I could not find this information in the available documents."

Context:
{context}

Question: {question}

Answer:"""

    # For demo we return a grounded response using the context
    # Replace this block with actual LLM call in production
    if not context.strip():
        return "I could not find this information in the available documents."

    # Simple heuristic: return the most relevant chunk + short summary
    first_chunk = context.split("[Source")[1] if "[Source" in context else context
    return (
        f"Based on the available documents:\n\n"
        f"{first_chunk[:600].strip()}...\n\n"
        f"(This is a demo extractive answer. "
        f"Connect an LLM such as GPT-4 / Claude / Llama-3 for full generative responses.)"
    )

def query(question: str, top_k: int = 4) -> Dict[str, Any]:
    docs = retrieve(question, top_k=top_k)
    context = format_context(docs)
    answer = generate_answer(question, context)

    sources = [
        {
            "source": d.metadata.get("source", "unknown"),
            "content_preview": d.page_content[:200] + "...",
        }
        for d in docs
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "num_sources": len(sources),
    }
