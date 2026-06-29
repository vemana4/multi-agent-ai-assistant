import pytest
from core.evaluator import evaluate_response
from core.logging import logger

def test_regression_faithfulness_gate():
    """
    CI/CD Regression Gate: Validates that faithful answers receive passing scores
    and that hallucinated answers are successfully caught and scored below the 0.75 threshold.
    """
    logger.info("CI/CD Regression test: Running Quality Gate evaluations...")
    
    # 1. High Faithfulness Test Case (Must Pass)
    query_ok = "What are the core components of the AetherAgent architecture?"
    context_ok = ["AetherAgent consists of LangGraph, FastAPI, SlowAPI rate-limiting, and FAISS vector stores."]
    response_ok = "The core components are FastAPI, LangGraph, FAISS, and SlowAPI."
    
    eval_ok = evaluate_response(query_ok, context_ok, response_ok)
    faithfulness_ok = eval_ok["faithfulness"]
    logger.info(f"CI/CD Gate - Pass Case: Faithfulness score = {faithfulness_ok}")
    
    # Assert faithfulness is above production threshold of 0.75
    assert faithfulness_ok >= 0.75, f"Faithfulness Quality Gate failed! Expected >= 0.75, got {faithfulness_ok}"

    # 2. Hallucination Test Case (Must Fail/Be flagged low)
    query_hallucinated = "What database is used for storing state in AetherAgent?"
    context_hallucinated = ["AetherAgent uses PostgreSQL and SQLite for state persistence checkpointers."]
    response_hallucinated = "AetherAgent saves state in MongoDB and Redis database cache."  # Hallucinated databases
    
    eval_fail = evaluate_response(query_hallucinated, context_hallucinated, response_hallucinated)
    faithfulness_fail = eval_fail["faithfulness"]
    logger.info(f"CI/CD Gate - Hallucinated Case: Faithfulness score = {faithfulness_fail}")
    
    # Assert hallucination was caught (should score low, < 0.6)
    assert faithfulness_fail < 0.60, f"Quality Gate failed to flag hallucination! Expected < 0.60, got {faithfulness_fail}"
    
    logger.info("CI/CD Regression checks passed successfully. Build deployment cleared.")
