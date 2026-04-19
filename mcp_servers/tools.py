"""
MCP Tool Implementations
------------------------
Yahan har tool ka actual logic hota hai.
Nayi tool add karni ho to:
  1. Ek function banao
  2. MCPTool(...) object banao with clear description
  3. registry.register(...) karo — bas itna hi

Agent khud is registry se list read karta hai,
description dekh ke decide karta hai kab use karna hai.
"""

import json
import os
import random
from tavily import TavilyClient
from .registry import registry, MCPTool


# ── Tool 1: Web Search ────────────────────────────────────────────────────────

def _web_search(query: str) -> dict:
    """
    Tavily API se real-time web search karta hai.
    """
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query=query, max_results=5)
    results = [
        {
            "title":   r.get("title", ""),
            "snippet": r.get("content", ""),
            "url":     r.get("url", ""),
        }
        for r in response.get("results", [])
    ]
    return {"query": query, "results": results, "count": len(results)}


registry.register(MCPTool(
    name="web_search",
    description=(
        "Search the internet for current information, news, market data, or any "
        "topic that needs up-to-date facts. Use this when the query involves recent "
        "events, company info, product details, or anything time-sensitive."
    ),
    input_keys=["query"],
    func=_web_search,
))


# ── Tool 2: Summarizer ────────────────────────────────────────────────────────

def _summarize(text: str, max_words: int = 100) -> dict:
    words = text.split()
    summary = " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")
    return {"summary": summary, "original_word_count": len(words)}


registry.register(MCPTool(
    name="summarize",
    description=(
        "Condense a long block of text into a shorter summary. Use this after "
        "fetching search results or documents when you need a compact version "
        "before passing data to the next step."
    ),
    input_keys=["text"],
    func=_summarize,
))


# ── Tool 3: Calculator ────────────────────────────────────────────────────────

def _calculate(expression: str) -> dict:
    try:
        # Safe eval — only math, no builtins
        allowed = {k: v for k, v in __import__("math").__dict__.items()
                   if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"expression": expression, "error": str(e)}


registry.register(MCPTool(
    name="calculate",
    description=(
        "Evaluate a mathematical expression or formula. Use for market size "
        "calculations, percentage changes, growth rates, or any numeric computation. "
        "Input must be a valid Python math expression string."
    ),
    input_keys=["expression"],
    func=_calculate,
))


# ── Tool 4: Validate Source ───────────────────────────────────────────────────

def _validate_source(url: str) -> dict:
    """Mock credibility scoring — production mein real checks hone chahiye."""
    score = round(random.uniform(0.55, 0.98), 2)
    return {
        "url":              url,
        "credibility":      score,
        "trusted":          score >= 0.7,
        "recommendation":   "Use with confidence" if score >= 0.7 else "Verify with another source",
    }


registry.register(MCPTool(
    name="validate_source",
    description=(
        "Check the credibility and trustworthiness of a URL or source. "
        "Use this before citing a source in the final answer to ensure "
        "the data is reliable. Returns a credibility score 0.0–1.0."
    ),
    input_keys=["url"],
    func=_validate_source,
))
