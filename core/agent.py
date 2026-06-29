import json
from typing import Dict, Any, List, Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from core.config import settings
from core.logging import logger
from core.database import get_langgraph_checkpointer
from core.tools import tools_list, tools_map
from core.rag import get_retriever, rerank_documents
from core.evaluator import evaluate_response

# 1. State Definition
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: List[str]            # Chunks retrieved from FAISS + BM25
    evaluation: Dict[str, Any]    # Faithfulness, Relevance scores
    route: str                    # Navigation routing path
    retry_count: int              # Critic regeneration counter
    user_id: str                  # Sandboxed User ID

# 2. Node Implementations

def router_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes the query and determines the next step:
    - Needs tool calling: 'tools'
    - Needs knowledge base search: 'retriever'
    - General discussion: 'generator'
    """
    messages = state["messages"]
    last_message = messages[-1].content.lower()
    
    logger.info(f"Router Node: Analyzing message content: '{last_message[:50]}...'")
    
    # Check for math, system info, datetime, or external API mentions
    if any(kw in last_message for kw in ["calculate", "math", "+", "-", "*", "/", "sqrt"]):
        route = "tools"
    elif any(kw in last_message for kw in ["system details", "system configuration", "operating system", "python version", "cpu cores", "cpu speed", "platform architecture"]):
        route = "tools"
    elif any(kw in last_message for kw in ["time", "date", "clock"]):
        route = "tools"
    elif any(kw in last_message for kw in ["external", "api", "flakey"]):
        route = "tools"
    # Check if retriever has documents and user is asking about docs
    elif any(kw in last_message for kw in ["document", "doc", "pdf", "txt", "search", "read", "summarize", "kb"]):
        route = "retriever"
    else:
        # Default route is general conversation
        route = "generator"
        
    logger.info(f"Router Node: Determined route: {route}")
    return {"route": route}

def retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes FAISS + BM25 Hybrid Search and applies Reranking.
    """
    messages = state["messages"]
    last_message = messages[-1].content
    logger.info(f"Retriever Node: Fetching context for query...")
    
    retriever = get_retriever()
    if not retriever:
        logger.warning("Retriever Node: Knowledge base is empty. Proceeding with empty context.")
        return {"context": []}
        
    # 1. Hybrid Search (FAISS + BM25 RRF)
    raw_docs = retriever.invoke(last_message)
    
    # 2. Rerank Chunks
    reranked_docs = rerank_documents(last_message, raw_docs, top_n=3)
    
    context_chunks = [doc.page_content for doc in reranked_docs]
    logger.info(f"Retriever Node: Ingested {len(context_chunks)} reranked context chunks.")
    
    return {"context": context_chunks}

def tool_executor_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes a matching tool based on keyword triggers.
    """
    messages = state["messages"]
    last_message = messages[-1].content.lower()
    logger.info("Tool Executor Node: Executing matching tool...")
    
    tool_output = ""
    tool_name = ""
    
    if any(kw in last_message for kw in ["calculate", "math", "+", "-", "*", "/", "sqrt"]):
        tool_name = "calculator"
        # Simple extraction of numeric equations
        clean_exp = last_message.replace("calculate", "").strip()
        tool_output = tools_map["calculator"].invoke(clean_exp)
        
    elif any(kw in last_message for kw in ["system", "os", "platform", "python"]):
        tool_name = "get_system_info"
        tool_output = tools_map["get_system_info"].invoke({})
        
    elif any(kw in last_message for kw in ["time", "date", "clock"]):
        tool_name = "datetime_query"
        tool_output = tools_map["datetime_query"].invoke({})
        
    elif any(kw in last_message for kw in ["external", "api", "flakey"]):
        tool_name = "query_external_api"
        # Extract query terms
        clean_q = last_message.replace("external", "").replace("api", "").strip()
        tool_output = tools_map["query_external_api"].invoke(clean_q)
        
    else:
        tool_name = "unknown"
        tool_output = "Error: No matching tool found for the request."
        
    logger.info(f"Tool Executor Node: Executed '{tool_name}'. Output: {tool_output}")
    
    # Return output as assistant AI message to feed generator node
    return {
        "messages": [AIMessage(content=f"[Tool Call: {tool_name}] Output: {tool_output}")]
    }

def generator_node(state: AgentState) -> Dict[str, Any]:
    """
    Generates response using Google Gemini or OpenAI. Falls back to mock content.
    """
    messages = state["messages"]
    context = state.get("context", [])
    
    # Check if this is a critic refinement iteration
    refinement_prompt = ""
    for msg in reversed(messages):
        if isinstance(msg, SystemMessage) and "faithfulness" in msg.content:
            refinement_prompt = msg.content
            break
            
    # Standard System Prompt
    system_prompt = (
        "You are AetherAgent, a production-grade multi-agent AI assistant.\n"
        "Generate a detailed, objective, and precise response.\n"
    )
    if context:
        system_prompt += f"Use the following retrieved context documents to ground your answer:\n{'-'*20}\n"
        system_prompt += "\n\n".join(context)
        system_prompt += f"\n{'-'*20}\nStrictly avoid facts not mentioned in the context above."
        
    if refinement_prompt:
        system_prompt += f"\n\n{refinement_prompt}"
        
    logger.info("Generator Node: Preparing completion call...")
    
    # Executing LLM Call
    provider = settings.LLM_PROVIDER
    gemini_key = settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY
    openai_key = settings.OPENAI_API_KEY
    
    response_text = ""
    
    if provider == "google" and gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model=settings.MODEL_NAME,
                google_api_key=gemini_key,
                temperature=0.2
            )
            llm_response = llm.invoke([
                SystemMessage(content=system_prompt),
                *messages
            ])
            response_text = str(llm_response.content)
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            response_text = f"Error generating Gemini response: {e}"
            
    elif provider == "openai" and openai_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=settings.MODEL_NAME,
                openai_api_key=openai_key,
                temperature=0.2
            )
            llm_response = llm.invoke([
                SystemMessage(content=system_prompt),
                *messages
            ])
            response_text = str(llm_response.content)
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            response_text = f"Error generating OpenAI response: {e}"
            
    else:
        # Mock Generator Response (Fallback)
        last_msg = messages[-1].content
        logger.info("Using Mock Generator Response.")
        
        # Check if critic refined previously
        if refinement_prompt:
            # Generate a "faithful" mock response
            response_text = "Based strictly on the document context, the requested factual points are: "
            if context:
                # Truncate to make it fit context exactly (mock faithfulness)
                response_text += context[0][:200] + " (Factually ground response successfully updated)."
            else:
                response_text += "No context documents are uploaded yet."
        else:
            # Standard mock replies
            if context:
                response_text = f"Based on the retrieved context, here is the answer: {context[0][:250]}..."
                # Randomly inject hallucination elements to test the Critic loop!
                # If query contains "simulate-hallucination", make it unfaithful
                if "simulate-hallucination" in last_msg.lower():
                    response_text += " Additionally, an unfaithful claim: The moon is made of green cheese."
            else:
                if "[Tool Call" in last_msg:
                    response_text = f"I have run the requested tool. Result summary: {last_msg}"
                else:
                    response_text = f"General Reply: Hello! I am AetherAgent. How can I help you? (Mock Mode)"
                    
    return {
        "messages": [AIMessage(content=response_text)]
    }

def critic_node(state: AgentState) -> Dict[str, Any]:
    """
    Evaluates response using evaluator faithfulness and relevancy metrics.
    """
    messages = state["messages"]
    context = state.get("context", [])
    
    last_human_query = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_human_query = msg.content
            break
            
    last_response = messages[-1].content
    
    logger.info("Critic Node: Triggering verify-before-delivery loop...")
    
    # If no context was retrieved (e.g. general chat or tools), evaluation is automatically green
    if not context:
        logger.info("Critic Node: No context to ground. Validation skipped (Passed).")
        return {
            "evaluation": {
                "faithfulness": 1.0,
                "faithfulness_reason": "No retrieved context grounding required.",
                "relevancy": 1.0,
                "relevancy_reason": "Direct general conversation reply."
            }
        }
        
    eval_results = evaluate_response(last_human_query, context, last_response)
    logger.info(f"Critic Node Results: Faithfulness={eval_results['faithfulness']}, Relevancy={eval_results['relevancy']}")
    
    return {"evaluation": eval_results}

# 3. Conditional Routers

def route_router(state: AgentState) -> str:
    return state["route"]

def route_critic(state: AgentState) -> str:
    """
    Loops back to generator (via Refinement system prompt) if faithfulness drops.
    """
    eval_data = state.get("evaluation", {})
    faithfulness = eval_data.get("faithfulness", 1.0)
    retry_count = state.get("retry_count", 0)
    
    if faithfulness < 0.75 and retry_count < 2:
        logger.warning(f"Critic Node: Low faithfulness score ({faithfulness}). Initiating refinement cycle {retry_count + 1}...")
        return "refine"
        
    logger.info("Critic Node: Checkpoint verified. Terminating execution graph.")
    return "end"

def refine_node(state: AgentState) -> Dict[str, Any]:
    """
    Appends a warning instruction to guide regeneration.
    """
    eval_data = state.get("evaluation", {})
    faithfulness = eval_data.get("faithfulness", 1.0)
    new_retry_count = state.get("retry_count", 0) + 1
    
    warning_msg = SystemMessage(
        content=(
            f"CRITICAL CRITIQUE: Your last response failed verification checks with a low faithfulness score "
            f"({faithfulness:.2f}). You must rewrite the response. Make sure every claim is directly supported "
            f"by the context. DO NOT make assumptions or hallucinate details outside the provided context."
        )
    )
    
    return {
        "messages": [warning_msg],
        "retry_count": new_retry_count
    }

# 4. Compiling the Graph
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("router", router_node)
workflow.add_node("retriever", retriever_node)
workflow.add_node("tools", tool_executor_node)
workflow.add_node("generator", generator_node)
workflow.add_node("critic", critic_node)
workflow.add_node("refine", refine_node)

# Set Entry Point
workflow.set_entry_point("router")

# Add Routing Paths
workflow.add_conditional_edges(
    "router",
    route_router,
    {
        "tools": "tools",
        "retriever": "retriever",
        "generator": "generator"
    }
)

# Connect tool and retriever outputs to the generator
workflow.add_edge("tools", "generator")
workflow.add_edge("retriever", "generator")

# Connect generator to Critic check
workflow.add_edge("generator", "critic")

# Dynamic Evaluation check route
workflow.add_conditional_edges(
    "critic",
    route_critic,
    {
        "refine": "refine",
        "end": END
    }
)

# Connect refinement back to Generator
workflow.add_edge("refine", "generator")

# Compile using MemorySaver for testing (persists in-memory)
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
agent_app = workflow.compile(checkpointer=checkpointer)
logger.info("LangGraph workflow compiled successfully with MemorySaver.")
