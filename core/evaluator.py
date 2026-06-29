import json
import re
from typing import List, Dict, Any, Tuple
from core.logging import logger
from core.config import settings

def _run_llm_inference(prompt: str, system_instruction: str = "You are an objective evaluator.") -> str:
    """
    Executes a direct LLM inference call based on active settings.
    Supports Google Gemini (google-genai/langchain) and OpenAI (openai).
    """
    provider = settings.LLM_PROVIDER
    
    # Try to load API keys dynamically
    gemini_key = settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY
    openai_key = settings.OPENAI_API_KEY
    
    if provider == "google" and gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model=settings.MODEL_NAME,
                google_api_key=gemini_key,
                temperature=0.0
            )
            response = llm.invoke([
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt}
            ])
            return str(response.content)
        except Exception as e:
            logger.error(f"Error in Gemini evaluator call: {e}")
            
    elif provider == "openai" and openai_key:
        try:
            # Lazy import to avoid errors if not installed
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            response = client.chat.completions.create(
                model="gpt-4-turbo" or settings.MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"Error in OpenAI evaluator call: {e}")
            
    # Mock fallback if keys/providers are unconfigured
    return "__FALLBACK__"

def _evaluate_faithfulness_llm(context: str, response: str) -> Tuple[float, str, List[Dict[str, Any]]]:
    """
    LLM-as-a-judge check for faithfulness.
    """
    system_instruction = (
        "You are an expert Critic. Your job is to check if a generated answer is fully supported "
        "by the retrieved context (evidence). You must output valid JSON."
    )
    
    prompt = f"""
    Retrieved Context:
    ---
    {context}
    ---
    
    Generated Response:
    ---
    {response}
    ---
    
    Task:
    1. Extract all factual statements/claims made in the generated response.
    2. For each claim, check if it is supported by the retrieved context.
    3. Output your assessment in JSON format with this structure:
    {{
        "claims": [
            {{
                "claim": "The exact statement made",
                "supported": true/false,
                "reason": "Brief explanation of support or contradiction"
            }}
        ],
        "faithfulness_score": 0.0 to 1.0 (ratio of supported claims to total claims)
    }}
    Ensure output contains only the JSON object. Do not include markdown formatting or backticks.
    """
    
    llm_output = _run_llm_inference(prompt, system_instruction)
    if llm_output == "__FALLBACK__":
        return -1.0, "API key unconfigured. Using fallback.", []
        
    try:
        # Clean JSON wrappers if present
        cleaned = re.sub(r"^```json\s*", "", llm_output, flags=re.MULTILINE)
        cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
        
        data = json.loads(cleaned)
        score = float(data.get("faithfulness_score", 0.0))
        claims = data.get("claims", [])
        
        # Format reasoning summary
        failed_claims = [c for c in claims if not c["supported"]]
        if not failed_claims:
            reasoning = "All generated claims are supported by the retrieved context."
        else:
            reasoning = f"{len(failed_claims)} claim(s) failed validation. e.g.: " + ", ".join([c["reason"] for c in failed_claims[:2]])
            
        return score, reasoning, claims
    except Exception as e:
        logger.error(f"Error parsing LLM faithfulness JSON: {e}. Output was: {llm_output}")
        return -1.0, f"Error parsing critic response: {str(e)}", []

def _evaluate_relevance_llm(query: str, response: str) -> Tuple[float, str]:
    """
    LLM-as-a-judge check for Answer Relevance.
    """
    system_instruction = "You are an objective QA inspector assessing relevance."
    prompt = f"""
    User Query: "{query}"
    Generated Response: "{response}"
    
    Task:
    Rate how directly and completely the response answers the query (on a scale of 0.0 to 1.0).
    A score of 1.0 means the answer perfectly resolves the question without extraneous fluff.
    A score of 0.0 means the response is completely irrelevant.
    
    Output format:
    JSON format:
    {{
        "relevance_score": 0.0 to 1.0,
        "reasoning": "Reason for the score"
    }}
    Do not output markdown code blocks. Just JSON.
    """
    
    llm_output = _run_llm_inference(prompt, system_instruction)
    if llm_output == "__FALLBACK__":
        return -1.0, "API key unconfigured. Using fallback."
        
    try:
        cleaned = re.sub(r"^```json\s*", "", llm_output, flags=re.MULTILINE)
        cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
        data = json.loads(cleaned)
        score = float(data.get("relevance_score", 0.0))
        reasoning = data.get("reasoning", "Successfully assessed.")
        return score, reasoning
    except Exception as e:
        logger.error(f"Error parsing LLM relevance JSON: {e}")
        return -1.0, f"Error parsing relevance: {str(e)}"

def _evaluate_fallback(query: str, context: str, response: str) -> Dict[str, Any]:
    """
    Calculates overlap-based fallback scores if LLMs are unavailable.
    - Faithfulness: Token overlap between response and context.
    - Relevance: Token overlap between response and query.
    """
    def clean_and_tokenize(text: str) -> List[str]:
        return re.findall(r'\w+', text.lower())
        
    context_tokens = set(clean_and_tokenize(context))
    response_tokens = clean_and_tokenize(response)
    query_tokens = set(clean_and_tokenize(query))
    
    if not response_tokens:
        return {
            "faithfulness": 0.0,
            "faithfulness_reason": "Empty response.",
            "relevancy": 0.0,
            "relevancy_reason": "Empty response.",
            "is_fallback": True
        }
        
    # Faithfulness fallback (ratio of response words that exist in context)
    # Filter out common stop words and structural query words to get meaningful overlap
    stop_words = {
        "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for", "with",
        "about", "by", "core", "components", "component", "framework", "frameworks", "system", "systems", "uses",
        "used", "using", "built", "created", "design", "designed", "platform", "platforms"
    }
    content_response_tokens = [t for t in response_tokens if t not in stop_words]
    
    if not content_response_tokens:
        content_response_tokens = response_tokens
        
    supported_count = sum(1 for t in content_response_tokens if t in context_tokens)
    faithfulness_score = supported_count / len(content_response_tokens)
    
    # Relevancy fallback (how many query words are represented in the response)
    relevance_stop_words = {"the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for", "with", "what", "where", "how", "who"}
    query_content = [q for q in query_tokens if q not in relevance_stop_words]
    if not query_content:
        query_content = list(query_tokens)
        
    matched_query_count = sum(1 for q in query_content if q in response_tokens)
    relevancy_score = matched_query_count / len(query_content) if query_content else 1.0
    
    return {
        "faithfulness": round(faithfulness_score, 2),
        "faithfulness_reason": f"Fallback metrics: {supported_count} response words matched context chunks.",
        "relevancy": round(relevancy_score, 2),
        "relevancy_reason": f"Fallback metrics: {matched_query_count} query words matched response.",
        "is_fallback": True
    }

def evaluate_response(query: str, context_chunks: List[str], response: str) -> Dict[str, Any]:
    """
    Public API: Computes faithfulness and answer relevancy metrics.
    Attempts LLM evaluation, falling back to word overlap if unavailable.
    """
    logger.info("Executing verification check on response...")
    
    context_text = "\n\n".join(context_chunks)
    
    # 1. Attempt LLM Faithfulness
    faith_score, faith_reason, claims = _evaluate_faithfulness_llm(context_text, response)
    
    # 2. Attempt LLM Relevance
    rel_score, rel_reason = _evaluate_relevance_llm(query, response)
    
    # If LLM metrics were bypassed/failed
    if faith_score < 0.0 or rel_score < 0.0:
        logger.info("LLM evaluator bypassed. Executing fallback metrics.")
        return _evaluate_fallback(query, context_text, response)
        
    return {
        "faithfulness": faith_score,
        "faithfulness_reason": faith_reason,
        "relevancy": rel_score,
        "relevancy_reason": rel_reason,
        "claims": claims,
        "is_fallback": False
    }
