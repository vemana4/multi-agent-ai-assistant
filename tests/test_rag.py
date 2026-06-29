import os
import shutil
import pytest
from core.config import settings
from core.rag import ingest_document, get_ingested_files, get_retriever, rerank_documents, load_documents_corpus
from langchain_core.documents import Document

@pytest.fixture(autouse=True)
def setup_and_teardown():
    # Setup temporary vector store path for testing
    old_store = settings.VECTOR_STORE_PATH
    settings.VECTOR_STORE_PATH = os.path.join(settings.VECTOR_STORE_PATH, "test_env")
    os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
    
    yield
    
    # Teardown: clear test directories
    if os.path.exists(settings.VECTOR_STORE_PATH):
        shutil.rmtree(settings.VECTOR_STORE_PATH)
    settings.VECTOR_STORE_PATH = old_store

def test_document_ingestion():
    # Ingest document
    file_name = "test_doc.txt"
    content = "The AetherAgent system is built using LangGraph and FastAPI. It leverages FAISS for vector DB operations."
    user_id = "test_user_id"
    
    result = ingest_document(file_name, content, user_id)
    
    assert result["filename"] == file_name
    assert result["chunks_count"] > 0
    assert result["status"] == "success"
    
    # Check ingested list
    files = get_ingested_files()
    assert len(files) == 1
    assert files[0]["filename"] == file_name
    assert files[0]["user_id"] == user_id

def test_hybrid_retriever():
    file_name = "kb_test.txt"
    content = "Python is an interpreted, high-level, general-purpose programming language. Created by Guido van Rossum."
    ingest_document(file_name, content, "tester")
    
    # Retrieve
    retriever = get_retriever()
    assert retriever is not None
    
    results = retriever.invoke("Who created python?")
    assert len(results) > 0
    # BM25 or FAISS should return Guido van Rossum in content
    assert any("Guido" in doc.page_content for doc in results)

def test_reranker():
    query = "LangGraph and FastAPI"
    docs = [
        Document(page_content="FastAPI is a modern web framework for building APIs with Python."),
        Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs."),
        Document(page_content="Baking a chocolate cake requires flour, sugar, and cocoa powder.")
    ]
    
    reranked = rerank_documents(query, docs, top_n=2)
    assert len(reranked) == 2
    # The first document should be either FastAPI or LangGraph (chocolate cake is completely irrelevant)
    assert "cake" not in reranked[0].page_content
    assert "cake" not in reranked[1].page_content
