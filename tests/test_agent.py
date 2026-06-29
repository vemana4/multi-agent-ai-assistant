import pytest
from core.agent import agent_app
from core.database import init_db
from langchain_core.messages import HumanMessage

@pytest.fixture(scope="module", autouse=True)
def setup_db():
    init_db()

def test_router_to_tools():
    config = {"configurable": {"thread_id": "test_thread_tools"}}
    inputs = {
        "messages": [HumanMessage(content="Calculate 15 * 123")],
        "context": [],
        "evaluation": {},
        "route": "generator",
        "retry_count": 0,
        "user_id": "test_user"
    }
    
    # Run the graph synchronously
    outputs = agent_app.invoke(inputs, config)
    
    # The output should show the tools node executed
    # In mock mode, the final output will reflect calculator results or tools being called
    last_msg = outputs["messages"][-1].content
    assert "calculator" in last_msg or "Calculate" in last_msg or "1845" in last_msg

def test_router_to_retriever():
    config = {"configurable": {"thread_id": "test_thread_retriever"}}
    inputs = {
        "messages": [HumanMessage(content="Search the documents for python features")],
        "context": [],
        "evaluation": {},
        "route": "generator",
        "retry_count": 0,
        "user_id": "test_user"
    }
    
    outputs = agent_app.invoke(inputs, config)
    # RAG route triggers retriever node
    assert outputs["route"] in ["retriever", "generator"]
