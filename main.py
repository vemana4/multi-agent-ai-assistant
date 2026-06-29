import os
import time
import aiosqlite

# Monkeypatch to resolve incompatibility between langgraph and aiosqlite >= 0.22.0
if not hasattr(aiosqlite.Connection, "is_alive"):
    aiosqlite.Connection.is_alive = lambda self: True
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from prometheus_client import REGISTRY, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from typing import List, Dict, Any, Optional

from core.config import settings
from core.logging import logger
from core.database import init_db, get_db, User
from core.auth import get_password_hash, verify_password, create_access_token, get_current_user
from core.rag import ingest_document, get_ingested_files, load_documents_corpus
from core.agent import agent_app, workflow
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Initialize Database
init_db()

# Initialize Rate Limiter
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="AetherAgent API",
    description="Production-Ready Stateful AI Agent Service with Guardrails",
    version="1.0.0"
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus Metrics Definition
# Clear registry to prevent duplicate timeseries on dev reload
for collector in list(REGISTRY._collector_to_names.keys()):
    REGISTRY.unregister(collector)

REQUEST_COUNT = Counter("api_requests_total", "Total count of API requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_duration_seconds", "API request latency", ["endpoint"])
AGENT_STEPS = Counter("agent_steps_total", "Total executed LangGraph node steps", ["node_name"])
EVAL_SCORES = Histogram("agent_evaluation_score", "Faithfulness and Relevance scores from Critic", ["metric"])

# Serve Static Files
# Ensure a static folder exists, though we'll keep UI in index.html for simplicity
os.makedirs("templates", exist_ok=True)

@app.middleware("http")
async def monitor_requests(request, call_next):
    endpoint = request.url.path
    # Bypassing metrics tracking for `/metrics`
    if endpoint == "/metrics":
        return await call_next(request)
        
    start_time = time.time()
    method = request.method
    
    try:
        response = await call_next(request)
        status_code = response.status_code
        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status_code).inc()
        return response
    except Exception as e:
        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=500).inc()
        raise e
    finally:
        latency = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)

# --- PUBLIC AUTH ENDPOINTS ---

@app.post("/register", status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.RATE_LIMIT_LIMIT)
def register_user(request: Request, username: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    logger.info(f"Auth: Register request for user '{username}'")
    existing_user = db.query(User).filter(User.username == username).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Username already registered.")
        
    hashed_pw = get_password_hash(password)
    new_user = User(username=username, hashed_password=hashed_pw)
    db.add(new_user)
    db.commit()
    logger.info(f"Auth: User '{username}' registered successfully.")
    return {"message": "User registered successfully", "username": username}

@app.post("/token")
@limiter.limit(settings.RATE_LIMIT_LIMIT)
def login_for_access_token(request: Request, form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    logger.info(f"Auth: Token login attempt for '{form_data.username}'")
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        logger.warning(f"Auth: Invalid credentials for user '{form_data.username}'")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    logger.info(f"Auth: Access token issued for '{user.username}'")
    return {"access_token": access_token, "token_type": "bearer"}

# --- AGENT CHAT ENDPOINT ---

@app.post("/chat")
@limiter.limit(settings.RATE_LIMIT_LIMIT)
async def chat_endpoint(
    request: Request,
    prompt: str = Form(...),
    thread_id: str = Form("default-thread"),
    llm_provider: Optional[str] = Form(None),
    gemini_key: Optional[str] = Form(None),
    openai_key: Optional[str] = Form(None),
    current_user: User = Depends(get_current_user)
):
    """
    Executes the persistent LangGraph Agent.
    Configuration parameters can be loaded dynamically from user credentials.
    """
    logger.info(f"Agent: User '{current_user.username}' invoked chat for thread '{thread_id}'")
    
    # Dynamically inject keys into settings for runtime execution if provided
    if llm_provider:
        settings.LLM_PROVIDER = llm_provider
    if gemini_key:
        settings.GEMINI_API_KEY = gemini_key
    if openai_key:
        settings.OPENAI_API_KEY = openai_key
        
    config = {"configurable": {"thread_id": f"{current_user.username}_{thread_id}"}}
    
    # LangGraph State representation
    inputs = {
        "messages": [HumanMessage(content=prompt)],
        "context": [],
        "evaluation": {},
        "route": "generator",
        "retry_count": 0,
        "user_id": current_user.username
    }
    
    steps = []
    final_output = ""
    evaluation_metrics = {}
    
    try:
        # Compile dynamically with AsyncSqliteSaver to support async checkpoints
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        db_file = settings.DATABASE_URL.replace("sqlite:///", "")
        
        async with AsyncSqliteSaver.from_conn_string(db_file) as checkpointer:
            dynamic_agent = workflow.compile(checkpointer=checkpointer)
            
            # Stream the agent steps execution
            async for event in dynamic_agent.astream(inputs, config, stream_mode="updates"):
                for node_name, state_update in event.items():
                    logger.info(f"LangGraph step: {node_name}")
                    AGENT_STEPS.labels(node_name=node_name).inc()
                    
                    # Check for updates and track logs
                    step_details = {"node": node_name}
                    if "route" in state_update:
                        step_details["route"] = state_update["route"]
                    if "context" in state_update:
                        step_details["context_count"] = len(state_update["context"])
                    if "evaluation" in state_update:
                        step_details["evaluation"] = state_update["evaluation"]
                        evaluation_metrics = state_update["evaluation"]
                        
                        # Record evaluation score into metrics
                        faith_score = evaluation_metrics.get("faithfulness", 1.0)
                        rel_score = evaluation_metrics.get("relevancy", 1.0)
                        EVAL_SCORES.labels(metric="faithfulness").observe(faith_score)
                        EVAL_SCORES.labels(metric="relevancy").observe(rel_score)
                        
                    steps.append(step_details)
                    
                    # Extract final response if it's the generator output
                    if node_name == "generator" and "messages" in state_update:
                        final_output = state_update["messages"][-1].content
                    
        # Load final values
        return {
            "query": prompt,
            "response": final_output,
            "evaluation": evaluation_metrics,
            "steps": steps,
            "thread_id": thread_id
        }
        
    except Exception as e:
        logger.error(f"Error executing agent workflow: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent workflow error: {str(e)}")

# --- DOCUMENT MANAGEMENT ENDPOINTS ---

@app.post("/upload")
@limiter.limit(settings.RATE_LIMIT_LIMIT)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user)
):
    try:
        content = await file.read()
        text_content = content.decode("utf-8")
        result = ingest_document(file.filename, text_content, current_user.username)
        logger.info(f"RAG: File '{file.filename}' processed successfully.")
        return result
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Only UTF-8 encoded text files are supported.")
    except Exception as e:
        logger.error(f"Error uploading file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"File upload error: {str(e)}")

@app.get("/files")
def list_files(current_user: User = Depends(get_current_user)):
    files = get_ingested_files()
    # Filter by user sandbox
    user_files = [f for f in files if f.get("user_id") == current_user.username]
    return user_files

@app.post("/test-rag")
def test_rag(
    request: Request,
    query: str = Form(...),
    current_user: User = Depends(get_current_user)
):
    """Directly queries RAG (FAISS + BM25) outside the LangGraph flow."""
    from core.rag import get_retriever, rerank_documents
    retriever = get_retriever()
    if not retriever:
        return {"query": query, "results": [], "info": "Retriever not initialized. Ingest docs first."}
        
    raw_docs = retriever.invoke(query)
    # Filter by user_id
    user_docs = [d for d in raw_docs if d.metadata.get("user_id") == current_user.username]
    
    reranked = rerank_documents(query, user_docs, top_n=3)
    results = [{"content": d.page_content, "metadata": d.metadata} for d in reranked]
    return {"query": query, "results": results}

# --- METRICS & HTML UI ---

@app.get("/metrics")
def get_metrics():
    """Prometheus metrics endpoint."""
    return HTMLResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/")
def get_index_page():
    """Serves the main single-page web interface."""
    index_path = os.path.join("templates", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(content="<h1>UI Template index.html not found.</h1>", status_code=404)

import os
if __name__ == "__main__":
    import uvicorn
    # Start server
    logger.info(f"Starting AetherAgent FastAPI application on {settings.HOST}:{settings.PORT}")
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
