import json
import os
import threading
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.config import settings
from core.logging import logger

# Thread safety lock for vector database modifications
db_lock = threading.Lock()

# Global variables to cache retrievers
_faiss_store = None
_bm25_retriever = None
_ensemble_retriever = None
_embeddings = None

def get_embeddings_model():
    global _embeddings
    if _embeddings is None:
        logger.info("Initializing HuggingFaceEmbeddings (all-MiniLM-L6-v2)...")
        # Load local lightweight embeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_folder=os.path.join(settings.VECTOR_STORE_PATH, "cache")
        )
    return _embeddings

def _get_raw_docs_path() -> str:
    return os.path.join(settings.VECTOR_STORE_PATH, "documents_corpus.json")

def load_documents_corpus() -> List[Dict[str, Any]]:
    path = _get_raw_docs_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading documents corpus: {e}")
    return []

def save_documents_corpus(corpus: List[Dict[str, Any]]):
    path = _get_raw_docs_path()
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(corpus, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Error saving documents corpus: {e}")

def build_retrievers():
    """
    Builds the FAISS and BM25 retrievers from scratch or loads from cache.
    Combined using an EnsembleRetriever (RRF - Reciprocal Rank Fusion).
    """
    global _faiss_store, _bm25_retriever, _ensemble_retriever
    
    with db_lock:
        corpus = load_documents_corpus()
        if not corpus:
            logger.info("No documents found in knowledge base. Retrievers not initialized.")
            _faiss_store = None
            _bm25_retriever = None
            _ensemble_retriever = None
            return None
            
        logger.info(f"Building retrievers from corpus of {len(corpus)} chunks...")
        documents = [
            Document(
                page_content=doc["text"],
                metadata=doc.get("metadata", {})
            ) for doc in corpus
        ]
        
        # 1. Initialize FAISS Vector Store
        embeddings = get_embeddings_model()
        faiss_dir = os.path.join(settings.VECTOR_STORE_PATH, "faiss")
        
        if os.path.exists(os.path.join(faiss_dir, "index.faiss")):
            logger.info("Loading existing FAISS index from disk...")
            try:
                _faiss_store = FAISS.load_local(
                    faiss_dir, 
                    embeddings, 
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                logger.error(f"Error loading local FAISS index: {e}. Rebuilding...")
                _faiss_store = FAISS.from_documents(documents, embeddings)
                _faiss_store.save_local(faiss_dir)
        else:
            logger.info("Creating new FAISS index...")
            _faiss_store = FAISS.from_documents(documents, embeddings)
            _faiss_store.save_local(faiss_dir)
            
        # 2. Initialize BM25 Lexical Retriever
        logger.info("Initializing BM25 lexical retriever...")
        _bm25_retriever = BM25Retriever.from_documents(documents)
        # Configure BM25 retrieve top K
        _bm25_retriever.k = 4
        
        # 3. Create Ensemble Retriever
        faiss_retriever = _faiss_store.as_retriever(search_kwargs={"k": 4})
        
        logger.info("Assembling EnsembleRetriever (FAISS + BM25)...")
        _ensemble_retriever = EnsembleRetriever(
            retrievers=[_bm25_retriever, faiss_retriever],
            weights=[0.4, 0.6]  # Weight FAISS slightly higher
        )
        
        return _ensemble_retriever

def get_retriever():
    global _ensemble_retriever
    if _ensemble_retriever is None:
        build_retrievers()
    return _ensemble_retriever

def ingest_document(file_name: str, content: str, user_id: str) -> Dict[str, Any]:
    """
    Ingests a document, chunks it, embeds it into FAISS, and registers it to BM25.
    """
    logger.info(f"Ingesting document: {file_name} for user: {user_id}")
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120
    )
    chunks = text_splitter.split_text(content)
    logger.info(f"Split {file_name} into {len(chunks)} chunks.")
    
    new_records = []
    for idx, chunk in enumerate(chunks):
        new_records.append({
            "text": chunk,
            "metadata": {
                "source": file_name,
                "user_id": user_id,
                "chunk_id": f"{file_name}_{idx}"
            }
        })
        
    with db_lock:
        corpus = load_documents_corpus()
        corpus.extend(new_records)
        save_documents_corpus(corpus)
        
    # Rebuild retrievers with the updated corpus
    build_retrievers()
    
    return {
        "filename": file_name,
        "chunks_count": len(chunks),
        "status": "success"
    }

def get_ingested_files() -> List[Dict[str, Any]]:
    corpus = load_documents_corpus()
    files = {}
    for doc in corpus:
        source = doc["metadata"].get("source", "unknown")
        user_id = doc["metadata"].get("user_id", "system")
        if source not in files:
            files[source] = {"filename": source, "chunks": 0, "user_id": user_id}
        files[source]["chunks"] += 1
    return list(files.values())

def rerank_documents(query: str, documents: List[Document], top_n: int = 3) -> List[Document]:
    """
    Applies reranking logic to narrow retrieved documents down to the most relevant.
    Uses a simple semantic similarity/token overlap calculation as a default fallback.
    """
    if not documents:
        return []
        
    logger.info(f"Reranking {len(documents)} documents for query...")
    
    # Simple lexical similarity matching as standard fallback reranking
    # A production-ready cross-encoder model can be integrated here, but for quick run
    # we compute token-overlap and distance ranking.
    query_tokens = set(query.lower().split())
    scored_docs = []
    
    for doc in documents:
        doc_tokens = set(doc.page_content.lower().split())
        overlap = len(query_tokens.intersection(doc_tokens))
        
        # Calculate overlap score
        score = overlap / len(query_tokens) if query_tokens else 0
        scored_docs.append((score, doc))
        
    # Sort descending by score
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Return top N documents
    reranked = [doc for score, doc in scored_docs[:top_n]]
    logger.info(f"Reranked top {len(reranked)} documents returned.")
    return reranked
