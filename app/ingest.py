"""
Document Ingestion Pipeline
- Load PDFs / TXT / MD
- Split into chunks
- Create embeddings
- Store in ChromaDB
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR = Path("data/sample_docs")
VECTOR_DIR = "vectorstore"
COLLECTION_NAME = "enterprise_docs"

def load_documents(data_dir: Path = DATA_DIR) -> List:
    """Load all supported documents from directory."""
    documents = []

    # PDFs
    pdf_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents.extend(pdf_loader.load())

    # Text / Markdown
    for pattern in ["**/*.txt", "**/*.md"]:
        txt_loader = DirectoryLoader(
            str(data_dir),
            glob=pattern,
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=True,
        )
        documents.extend(txt_loader.load())

    print(f"Loaded {len(documents)} documents")
    return documents

def chunk_documents(documents, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    return chunks

def get_embeddings():
    """Local sentence-transformers embeddings (no API key needed)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def build_vectorstore(chunks, persist_directory: str = VECTOR_DIR):
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=COLLECTION_NAME,
    )
    # Chroma persists automatically with a persist_directory.
    print(f"Vector store persisted to {persist_directory}")
    return vectorstore

def main():
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        # Create a sample document for demo
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        sample = DATA_DIR / "company_policy.txt"
        sample.write_text(
            """
            ACME Corp Employee Handbook - 2025

            Leave Policy:
            All full-time employees are entitled to 18 days of paid leave per year.
            Sick leave is separate and limited to 12 days. Leave requests must be
            submitted at least 7 days in advance through the HR portal.

            Work From Home:
            Employees may work remotely up to 3 days per week with manager approval.
            Core collaboration hours are 11:00 AM – 4:00 PM IST.

            Code of Conduct:
            Harassment, discrimination, or any form of misconduct will result in
            immediate disciplinary action including termination.

            Data Security:
            All company data must be stored only on approved cloud services.
            Sharing credentials or using personal email for official communication
            is strictly prohibited.
            """
        )
        print(f"Created sample document: {sample}")

    docs = load_documents()
    if not docs:
        print("No documents found. Place PDFs/TXTs in data/sample_docs/")
        return

    chunks = chunk_documents(docs)
    build_vectorstore(chunks)
    print("Ingestion complete.")

if __name__ == "__main__":
    main()
