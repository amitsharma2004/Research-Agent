"""
Research Agent — LangGraph core
--------------------------------
Flow:
  user query
      │
      ▼
  [plan_node]  ← LLM decides which tools to call (reads registry)
      │
      ▼
  [validate_tool_node]  ← GUARD: is this tool real? inputs valid?
      │                   if not → HALLUCINATED_TOOL error, stop
      ▼
  [execute_tool_node]  ← actually runs the MCP tool
      │
      ▼
  [check_done_node]  ← enough evidence? loop or synthesize
      │
      ▼
  [synthesize_node]  ← build final AgentResponse
"""

import json
import os
from typing import TypedDict, List, Any, Optional

from dotenv import load_dotenv
load_dotenv()  # must run before any LLM client is created

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from mcp_servers.registry import registry
from mcp_servers import tools as _  # side-effect: registers all tools
from schemas.output import AgentResponse, AgentError, ErrorCode, ToolCall


MAX_ITERATIONS = 6


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query:           str
    tool_calls:      List[ToolCall]
    iterations:      int
    done:            bool
    error:           Optional[AgentError]
    next_tool:       Optional[dict]   # {"name": ..., "inputs": {...}}
    scratchpad:      List[str]        # agent ke notes
    final_answer:    Optional[str]


# ── LLM ───────────────────────────────────────────────────────────────────────

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    max_tokens=1024,
)


def _build_system_prompt() -> str:
    tools_list = registry.list_tools()
    # Plain text format — avoid JSON structure that triggers tool-calling mode
    tools_text = ""
    for t in tools_list:
        keys = ", ".join(t["input_keys"])
        tools_text += f'- "{t["name"]}": {t["description"]} (required inputs: {keys})\n'

    return f"""You are a research agent. You have access to these tools:

{tools_text}

Your job:
1. Read the user query and the current scratchpad (previous tool results).
2. Decide: do you need to call another tool, or do you have enough to answer?
3. Respond ONLY with a raw JSON object — no markdown, no code fences, no explanation.

If you need a tool:
{{"action": "call_tool", "tool_name": "<exact tool name from list above>", "inputs": {{...}}}}

If you are done:
{{"action": "finish", "answer": "<your final answer based on evidence>"}}

CRITICAL RULES:
- Respond with ONLY the JSON object, nothing else.
- tool_name MUST exactly match one of the names listed above.
- Never invent a tool name. If unsure, use "finish".
- inputs must contain all required keys for that tool.
- Keep answers grounded in actual tool results from the scratchpad.
"""


# ── Nodes ─────────────────────────────────────────────────────────────────────

def plan_node(state: AgentState) -> AgentState:
    """LLM decides: call a tool OR finish."""
    scratchpad_text = "\n".join(state["scratchpad"]) or "No results yet."
    messages = [
        SystemMessage(content=_build_system_prompt()),
        HumanMessage(content=(
            f"Query: {state['query']}\n\n"
            f"Scratchpad (previous results):\n{scratchpad_text}\n\n"
            f"Iterations used: {state['iterations']} / {MAX_ITERATIONS}\n"
            "What do you do next? Reply with JSON only."
        )),
    ]
    try:
        response = llm.invoke(messages)
        raw = response.content.strip()
        # strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        decision = json.loads(raw)
    except Exception as e:
        state["error"] = AgentError(
            code=ErrorCode.LLM_ERROR,
            message="LLM response could not be parsed",
            detail=str(e),
        )
        state["done"] = True
        return state

    if decision.get("action") == "finish":
        state["final_answer"] = decision.get("answer", "")
        state["done"] = True
    else:
        state["next_tool"] = {
            "name":   decision.get("tool_name"),
            "inputs": decision.get("inputs", {}),
        }
        state["done"] = False

    return state


def validate_tool_node(state: AgentState) -> AgentState:
    """
    GUARD: check that the tool the LLM wants actually exists in the registry.
    If not → HALLUCINATED_TOOL error. Agent stops cleanly.
    """
    if state.get("done") or state.get("error"):
        return state

    nt = state.get("next_tool", {})
    tool_name = nt.get("name")
    inputs    = nt.get("inputs", {})

    if not registry.exists(tool_name):
        known = [t["name"] for t in registry.list_tools()]
        state["error"] = AgentError(
            code=ErrorCode.HALLUCINATED_TOOL,
            message=f"Agent requested unknown tool: '{tool_name}'",
            detail=f"Known tools: {known}",
        )
        state["tool_calls"].append(ToolCall(
            tool_name=tool_name or "unknown",
            input=inputs,
            output=None,
            success=False,
            error=f"Tool '{tool_name}' not in registry — possible hallucination",
        ))
        state["done"] = True
        return state

    # Check required inputs
    tool = registry.get(tool_name)
    missing = [k for k in tool.input_keys if k not in inputs]
    if missing:
        state["error"] = AgentError(
            code=ErrorCode.TOOL_VALIDATION_FAIL,
            message=f"Tool '{tool_name}' called with missing inputs: {missing}",
        )
        state["done"] = True
        return state

    return state


def execute_tool_node(state: AgentState) -> AgentState:
    """Calls the MCP tool and records result on the scratchpad."""
    if state.get("done") or state.get("error"):
        return state

    nt        = state["next_tool"]
    tool_name = nt["name"]
    inputs    = nt["inputs"]

    try:
        result = registry.call(tool_name, inputs)
        tc = ToolCall(
            tool_name=tool_name,
            input=inputs,
            output=result,
            success=True,
            note="Tool validated and executed successfully",
        )
        state["tool_calls"].append(tc)
        state["scratchpad"].append(
            f"[Tool: {tool_name}] Input: {inputs}\nOutput: {json.dumps(result, indent=2)}"
        )
    except Exception as e:
        tc = ToolCall(
            tool_name=tool_name,
            input=inputs,
            output=None,
            success=False,
            error=str(e),
        )
        state["tool_calls"].append(tc)
        state["scratchpad"].append(f"[Tool: {tool_name}] FAILED: {e}")

    state["iterations"] += 1
    state["next_tool"] = None
    return state


def check_done_node(state: AgentState) -> AgentState:
    """Hard stop if max iterations reached."""
    if state.get("done") or state.get("error"):
        return state
    if state["iterations"] >= MAX_ITERATIONS:
        state["error"] = AgentError(
            code=ErrorCode.MAX_ITERATIONS,
            message=f"Reached max iterations ({MAX_ITERATIONS}) without finishing",
        )
        state["done"] = True
    return state


def synthesize_node(state: AgentState) -> AgentState:
    """Wraps everything into the final AgentResponse (stored on state)."""
    return state   # response is built in run_agent() below


# ── Graph wiring ──────────────────────────────────────────────────────────────

def _router(state: AgentState) -> str:
    if state.get("done") or state.get("error"):
        return "synthesize"
    return "validate_tool"


def build_graph() -> Any:
    g = StateGraph(AgentState)
    g.add_node("plan",          plan_node)
    g.add_node("validate_tool", validate_tool_node)
    g.add_node("execute_tool",  execute_tool_node)
    g.add_node("check_done",    check_done_node)
    g.add_node("synthesize",    synthesize_node)

    g.set_entry_point("plan")
    g.add_conditional_edges("plan", _router, {
        "validate_tool": "validate_tool",
        "synthesize":    "synthesize",
    })
    g.add_edge("validate_tool", "execute_tool")
    g.add_edge("execute_tool",  "check_done")
    g.add_conditional_edges("check_done", _router, {
        "validate_tool": "plan",     # loop back: let LLM plan the next tool
        "synthesize":    "synthesize",
    })
    g.add_edge("synthesize", END)

    return g.compile()


graph = build_graph()


# ── Public entry point ────────────────────────────────────────────────────────

def run_agent(query: str) -> AgentResponse:
    initial_state: AgentState = {
        "query":        query,
        "tool_calls":   [],
        "iterations":   0,
        "done":         False,
        "error":        None,
        "next_tool":    None,
        "scratchpad":   [],
        "final_answer": None,
    }

    final_state = graph.invoke(initial_state)

    if final_state.get("error"):
        return AgentResponse(
            success=False,
            query=query,
            error=final_state["error"],
            tool_calls=final_state["tool_calls"],
            iterations=final_state["iterations"],
        )

    return AgentResponse(
        success=True,
        query=query,
        data=final_state["final_answer"],
        tool_calls=final_state["tool_calls"],
        iterations=final_state["iterations"],
        summary=f"Completed in {final_state['iterations']} iteration(s) using "
                f"{len(final_state['tool_calls'])} tool call(s).",
    )
