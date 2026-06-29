import pytest
from core.evaluator import evaluate_response

def test_fallback_evaluation_high_faithfulness():
    query = "What framework is used for multi-agent systems?"
    context = ["AetherAgent uses LangGraph for multi-agent orchestration and FastAPI for serving requests."]
    response = "The framework used is LangGraph."
    
    eval_results = evaluate_response(query, context, response)
    
    assert eval_results["is_fallback"] is True
    # The word tokens in response: ["the", "framework", "used", "is", "langgraph"]
    # Stop words: {"the", "is"}
    # Content tokens: ["framework", "used", "langgraph"]
    # All are in context, so faithfulness should be 1.0!
    assert eval_results["faithfulness"] == 1.0
    # Query content: ["framework", "used", "multi", "agent", "systems"]
    # Match count: ["framework", "used"] exist in response, score = 2 / 5 = 0.4
    assert eval_results["relevancy"] > 0.0

def test_fallback_evaluation_hallucination():
    query = "What framework is used for multi-agent systems?"
    context = ["AetherAgent uses LangGraph for multi-agent orchestration."]
    response = "The framework used is React and Django."
    
    eval_results = evaluate_response(query, context, response)
    
    # "React", "Django" are not in context, so faithfulness should be low!
    # Content tokens: ["framework", "used", "react", "django"]
    # Match: ["framework", "used"] in context. Score: 2/4 = 0.5
    assert eval_results["faithfulness"] < 0.8
