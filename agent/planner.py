"""
Query Planner — small/fast model
---------------------------------
Runs BEFORE the main agent. Classifies the query and decides:
  - what type of query it is
  - short or detailed response needed
  - whether tools are required
  - which specific tools to use

Returns both the QueryPlan and token usage for the planner call.
"""

import json
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from mcp_servers.registry import registry
from schemas.output import QueryPlan, TokenUsage


# Small/fast model for planning — low cost, temperature=0 for determinism
planner_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=512,
)


def _planner_prompt() -> str:
    available_tools = [t["name"] for t in registry.list_tools()]
    tools_str = ", ".join(available_tools)

    return f"""You are a query classifier. Analyze the user query and return a JSON plan.

Available tools: {tools_str}

Classify the query and return ONLY this JSON (no markdown, no explanation):
{{
  "query_type": "<one of: math, science, current_events, general_knowledge, coding, creative, other>",
  "response_style": "<one of: short, detailed, step_by_step>",
  "needs_tools": <true or false>,
  "tools_to_use": ["<tool names from available list, empty array if needs_tools is false>"],
  "reasoning": "<one sentence why you made this decision>"
}}

RULES:
- needs_tools = true ONLY if query needs real-time data, web search, calculations, or source validation
- needs_tools = false for general knowledge, definitions, explanations, creative writing, simple math
- tools_to_use must only contain names from the available tools list
- response_style = short for simple factual questions, detailed for research, step_by_step for how-to
"""


def run_planner(query: str) -> tuple[QueryPlan, TokenUsage]:
    """
    Classify the query and return (QueryPlan, TokenUsage).
    Falls back to a safe default plan if parsing fails.
    """
    messages = [
        SystemMessage(content=_planner_prompt()),
        HumanMessage(content=f"Query: {query}"),
    ]

    usage = TokenUsage()

    try:
        response = planner_llm.invoke(messages)

        # capture token usage from response metadata
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage.planner_input  = response.usage_metadata.get("input_tokens", 0)
            usage.planner_output = response.usage_metadata.get("output_tokens", 0)

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        data = json.loads(raw)

        valid_tools    = [t["name"] for t in registry.list_tools()]
        filtered_tools = [t for t in data.get("tools_to_use", []) if t in valid_tools]

        plan = QueryPlan(
            query_type=data.get("query_type", "other"),
            response_style=data.get("response_style", "detailed"),
            needs_tools=data.get("needs_tools", True),
            tools_to_use=filtered_tools,
            reasoning=data.get("reasoning", ""),
        )
        return plan, usage

    except Exception as e:
        print(f"[Planner] Failed to parse plan, using fallback: {e}")
        return QueryPlan(
            query_type="other",
            response_style="detailed",
            needs_tools=True,
            tools_to_use=[],
            reasoning="Planner failed, main agent will decide tool usage",
        ), usage
