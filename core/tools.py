import math
import sys
import os
import platform
import random
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain_core.tools import tool
from core.logging import logger

# Simulate a flakey external API call to demonstrate Tenacity retry functionality
flakey_api_calls_count = 0

class ExternalServiceUnavailable(Exception):
    """Exception raised when simulated external API fails."""
    pass

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=0.5, min=1, max=4),
    retry=retry_if_exception_type(ExternalServiceUnavailable),
    reraise=True
)
def _call_resilient_flakey_api(query: str) -> str:
    global flakey_api_calls_count
    flakey_api_calls_count += 1
    
    logger.info(f"[Retry Attempt {flakey_api_calls_count}] Calling resilient flakey API for: {query}...")
    
    # Fail 2 times, then succeed
    if flakey_api_calls_count <= 2:
        logger.warning(f"External API failed with 503 Service Unavailable on attempt {flakey_api_calls_count}")
        raise ExternalServiceUnavailable("Simulated transient 503 Service Unavailable error.")
        
    logger.info("External API call succeeded on attempt 3!")
    # Reset count for future calls
    flakey_api_calls_count = 0
    
    return f"Resilient API Result: Query matches relevant indices. Context payload retrieved successfully."

@tool
def get_system_info() -> str:
    """Returns local system details including OS, Platform, Python Version, and environment details."""
    try:
        sys_info = {
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "python_version": sys.version,
            "cpu_cores": os.cpu_count() or 1
        }
        return f"System Information: {sys_info}"
    except Exception as e:
        logger.error(f"Error fetching system info: {e}")
        return f"Error: Unable to fetch system information: {str(e)}"

@tool
def calculator(expression: str) -> str:
    """Evaluates simple mathematical expressions. Input should be basic math like '2 + 2' or 'sqrt(16) * 5'."""
    try:
        # Safe math functions mapping
        safe_dict = {
            'abs': abs,
            'round': round,
            'sqrt': math.sqrt,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'log': math.log,
            'exp': math.exp,
            'pi': math.pi,
            'e': math.e,
        }
        # Safely evaluate expression
        # Remove any unwanted modules/characters
        clean_expr = expression.replace("__", "").replace("import", "").replace("eval", "")
        result = eval(clean_expr, {"__builtins__": None}, safe_dict)
        return f"Expression: {expression} = {result}"
    except Exception as e:
        logger.error(f"Error evaluating math expression: {e}")
        return f"Error: Could not calculate '{expression}'. Details: {str(e)}"

@tool
def datetime_query() -> str:
    """Returns the current date and time."""
    from datetime import datetime
    now = datetime.now()
    return f"Current Date and Time: {now.strftime('%Y-%m-%d %H:%M:%S')}"

@tool
def query_external_api(query: str) -> str:
    """Calls a resilient external API (wrapped in tenacity retries) to fetch supplementary information."""
    try:
        # Executes the tenacity retry block
        result = _call_resilient_flakey_api(query)
        return result
    except Exception as e:
        logger.critical(f"External API failed permanently: {e}")
        return f"Error: Simulated External API is down permanently. Reason: {str(e)}"

# Register tools for LangGraph
tools_list = [get_system_info, calculator, datetime_query, query_external_api]
tools_map = {tool.name: tool for tool in tools_list}
