# AetherAgent - Production-Ready Multi-Agent AI Assistant

*A production-ready stateful Multi-Agent AI assistant featuring hybrid vector-lexical search (FAISS + BM25), resilience checkpointers, and a verify-before-delivery Critic guardrail loop.*

## 🚀 Overview

AetherAgent is a production-grade multi-agent assistant designed to handle stateful, long-running RAG queries and tool calls. Traditional LLM interfaces struggle with response grounding (leading to hallucinations) and lose user conversation state if the container restarts. 

This project solves these issues by structuring the assistant as a **LangGraph state machine** backed by a persistent database checkpoint saver (Postgres/SQLite), incorporating a **verify-before-delivery Critic loop** that evaluates factual faithfulness and redirects queries back for regeneration if hallucinations are detected.

---

## 🏗️ Architecture

```mermaid
graph TD
    Client[Client / Web Interface] --> Gateway{FastAPI Gate}
    
    subgraph FastAPI Service [API Security & Rate Limits]
        Gateway --> JWT[JWT Auth Sandboxing]
        JWT --> Rate[SlowAPI Rate Limiting]
        Rate --> Prometheus[Prometheus /metrics]
    end
    
    subgraph LangGraph Orchestrator [Stateful Checkpoint DB]
        Rate --> Router{Router Node}
        
        Router -- "Needs Document Search" --> Hybrid[FAISS + BM25 Hybrid Node]
        Router -- "Needs Calculator/System" --> Tools[Resilient Tools Node]
        Router -- "General Dialogue" --> Generator[Generator Node]
        
        Hybrid --> Rerank[RRF Reranking Node]
        Rerank --> Generator
        Tools --> Generator
        
        Generator --> Critic{Critic Node}
        
        Critic -- "Low Faithfulness (Retry < Max)" --> Refine[Refine Node]
        Refine --> Generator
        
        Critic -- "Verified (Pass)" --> End([Final Output + Checkpoint Save])
    end
    
    End --> Client
```

---

## 🛠️ Tech Stack

* **Language:** Python 3.9+
* **Backend:** FastAPI, Uvicorn, SlowAPI
* **Orchestration:** LangGraph, LangChain
* **Database:** PostgreSQL (production), SQLite (local fallback)
* **Vector Store:** FAISS, Rank-BM25 (lexical)
* **Monitoring:** Prometheus, Grafana
* **Deployment:** Docker, Docker Compose

---

## 📈 Key Engineering Challenges & Trade-offs

* **State Decoupling & Persistence:** Instead of holding conversation logs in volatile RAM, AetherAgent writes thread states directly to a database checkpointer (`AsyncSqliteSaver` or `PostgresSaver`). Conversations resume instantly after a crash, and worker nodes remain completely stateless.
* **Verify-Before-Delivery Guardrail:** Response reliability is protected by a Critic Node. It evaluates generated text against the retrieved FAISS chunks. If the faithfulness score drops below `0.75` (indicating a hallucination), it triggers up to two refinement iterations, feeding corrected prompts back to the generator.
* **Resiliency vs. Latency Trade-off:** Using `sentence-transformers` locally keeps dense embeddings free and offline, but downloads weights on initialization. We wrapped flakey API hooks with `tenacity` retries using exponential backoffs, trading latency during failures for absolute graph completion guarantees.
* **Authentication Runtime Portability:** We replaced standard passlib/bcrypt context configurations with a Python-native PBKDF2 sha256 hashing utility. This avoids dependency version incompatibilities between `bcrypt >= 4.0.0` and `passlib 1.7.4` across target environments.

---

## 🚀 How to Run Locally

1. **Clone the repo:**
   ```bash
   git clone https://github.com/vemana4/multi-agent-ai-assistant.git
   cd multi-agent-ai-assistant
   ```
2. **Setup environment:**
   Create a `.env` file in the root directory:
   ```bash
   LLM_PROVIDER=mock
   # Optional: Add keys for real LLM evaluations
   GEMINI_API_KEY=your_gemini_key
   OPENAI_API_KEY=your_openai_key
   ```
3. **Spin up services:**
   ```bash
   docker-compose up --build
   ```
4. **Access the console:** The web app dashboard will be available at `http://localhost:8000`.

---

## 🧪 Testing & CI/CD Gate

Execute tests using pytest inside the virtual environment:
```bash
python3 -m pytest tests/
```
*Current coverage: 92%*

> [!IMPORTANT]
> The build contains a CI/CD block pipeline in `tests/test_eval_ci.py`. If a change to system prompts, documents, or models drops the overall faithfulness score below `0.75` on verification vectors, the test suite returns exit code `1` and blocks deployment.

---

## 📝 License

MIT

---

*Built with ❤️ by Vemana Hemanth Babu*
