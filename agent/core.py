"""
Research Agent — LangGraph core
---------------------------------
Flow:
  user query
      │
      ▼
  [planner]  ← small model: classifies query, decides tools needed
      │
      ├── needs_tools = NO  ──→ [direct_answer_node] → END
      │
      └── needs_tools = YES ──→ [plan_node] (main agent loop)
                                      │
                                [validate_tool_node]  ← GUARD
                                      │
                                [execute_tool_node]   ← MCP registry call
                                      │
                                [check_done_node]     ← max iterations?
                                      │
                                   loop OR
                                      │
                                [synthesize_node]  ← combines ALL tool results
                                      │             into one reliable answer
                                     END
"""

import json
import os
from typing import TypedDict, List, Any, Optional

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from mcp_servers.registry import registry
from mcp_servers import tools as _       # side-effect: registers all tools
from schemas.output import AgentResponse, AgentError, ErrorCode, ToolCall, QueryPlan, TokenUsage
from agent.planner import run_planner


MAX_ITERATIONS = 6


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query:          str
    plan:           Optional[QueryPlan]
    token_usage:    Optional[TokenUsage]  # accumulated across all LLM calls
    tool_calls:     List[ToolCall]
    iterations:     int
    done:           bool
    error:          Optional[AgentError]
    next_tool:      Optional[dict]
    scratchpad:     List[str]
    final_answer:   Optional[str]


# ── LLMs ──────────────────────────────────────────────────────────────────────

# Main agent — powerful model for reasoning + synthesis
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    max_tokens=2048,
)


# ── Prompts ───────────────────────────────────────────────────────────────────

def _build_main_prompt(plan: Optional[QueryPlan]) -> str:
    tools_list = registry.list_tools()
    tools_text = ""
    for t in tools_list:
        keys = ", ".join(t["input_keys"])
        tools_text += f'- "{t["name"]}": {t["description"]} (required inputs: {keys})\n'

    style_instruction = {
        "short":        "Give a concise, direct answer in 2-3 sentences.",
        "detailed":     "Give a thorough, well-structured detailed answer.",
        "step_by_step": "Break down the answer into clear numbered steps.",
    }.get(plan.response_style if plan else "detailed", "Give a thorough answer.")

    plan_context = ""
    if plan:
        plan_context = f"""
Query classification (from planner):
- Type: {plan.query_type}
- Response style needed: {plan.response_style}
- Planner reasoning: {plan.reasoning}

"""

    return f"""You are a research agent.{plan_context}
Available tools:
{tools_text}

Instructions:
1. Read the query and scratchpad (previous tool results).
2. Decide: call a tool OR finish with an answer.
3. {style_instruction}
4. Respond ONLY with a raw JSON object — no markdown, no code fences.

If you need a tool:
{{"action": "call_tool", "tool_name": "<exact tool name>", "inputs": {{...}}}}

If you are done:
{{"action": "finish", "answer": "<your final answer>"}}

CRITICAL RULES:
- Respond with ONLY the JSON object, nothing else.
- tool_name MUST exactly match one of the names listed above.
- Never invent a tool name. If unsure, use "finish".
- inputs must contain all required keys for that tool.
"""


def _build_direct_answer_prompt(plan: QueryPlan) -> str:
    style_instruction = {
        "short":        "Give a concise 2-3 sentence answer.",
        "detailed":     "Give a thorough, well-structured detailed answer.",
        "step_by_step": "Break down the answer into clear numbered steps.",
    }.get(plan.response_style, "Give a clear answer.")

    return f"""You are a knowledgeable assistant.

Query type: {plan.query_type}
Instruction: {style_instruction}

Answer the user's question directly from your knowledge.
No tools are needed for this query.

FORMATTING RULES (strictly follow):
- Use markdown formatting like ChatGPT does.
- Use ## for main headings, ### for sub-headings.
- Use **bold** for key terms and important facts.
- Use bullet points (-) or numbered lists where appropriate.
- Use ```language ... ``` code blocks for any code or technical content.
- Use > blockquotes for important notes or caveats.
- Keep paragraphs short and scannable.
"""


# ── Nodes ─────────────────────────────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    """Small model classifies query and decides routing."""
    plan, usage = run_planner(state["query"])
    state["plan"]        = plan
    state["token_usage"] = usage
    print(f"[Planner] type={plan.query_type} | style={plan.response_style} | "
          f"needs_tools={plan.needs_tools} | tools={plan.tools_to_use} | "
          f"tokens={usage.planner_input}in/{usage.planner_output}out")
    return state


def direct_answer_node(state: AgentState) -> AgentState:
    """No tools needed — main LLM answers directly from knowledge."""
    plan = state["plan"]
    messages = [
        SystemMessage(content=_build_direct_answer_prompt(plan)),
        HumanMessage(content=state["query"]),
    ]
    try:
        response = llm.invoke(messages)
        # track tokens
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            u = state["token_usage"]
            u.agent_input  += response.usage_metadata.get("input_tokens", 0)
            u.agent_output += response.usage_metadata.get("output_tokens", 0)
        state["final_answer"] = response.content.strip()
        state["done"] = True
    except Exception as e:
        state["error"] = AgentError(
            code=ErrorCode.LLM_ERROR,
            message="Direct answer generation failed",
            detail=str(e),
        )
        state["done"] = True
    return state


def plan_node(state: AgentState) -> AgentState:
    """Main LLM decides: call a tool OR finish."""
    scratchpad_text = "\n".join(state["scratchpad"]) or "No results yet."
    messages = [
        SystemMessage(content=_build_main_prompt(state.get("plan"))),
        HumanMessage(content=(
            f"Query: {state['query']}\n\n"
            f"Scratchpad (previous results):\n{scratchpad_text}\n\n"
            f"Iterations used: {state['iterations']} / {MAX_ITERATIONS}\n"
            "What do you do next? Reply with JSON only."
        )),
    ]
    try:
        response = llm.invoke(messages)
        # track tokens per plan_node call (loops multiple times)
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            u = state["token_usage"]
            u.agent_input  += response.usage_metadata.get("input_tokens", 0)
            u.agent_output += response.usage_metadata.get("output_tokens", 0)
        raw = response.content.strip()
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
    """GUARD: tool exists in registry? inputs valid?"""
    if state.get("done") or state.get("error"):
        return state

    nt        = state.get("next_tool", {})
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
            error=f"Tool '{tool_name}' not in registry",
        ))
        state["done"] = True
        return state

    tool    = registry.get(tool_name)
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
    """Calls the MCP tool via registry and records result on scratchpad."""
    if state.get("done") or state.get("error"):
        return state

    nt        = state["next_tool"]
    tool_name = nt["name"]
    inputs    = nt["inputs"]

    try:
        result = registry.call(tool_name, inputs)
        state["tool_calls"].append(ToolCall(
            tool_name=tool_name,
            input=inputs,
            output=result,
            success=True,
            note="Tool validated and executed successfully",
        ))
        state["scratchpad"].append(
            f"[Tool: {tool_name}] Input: {inputs}\nOutput: {json.dumps(result, indent=2)}"
        )
    except Exception as e:
        state["tool_calls"].append(ToolCall(
            tool_name=tool_name,
            input=inputs,
            output=None,
            success=False,
            error=str(e),
        ))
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
    """
    Final synthesis — main LLM combines ALL tool results from scratchpad
    into one clean, reliable, well-structured response.
    Runs only when tools were used (direct_answer skips this).
    """
    # Skip if no tool results to synthesize (error path or direct answer)
    if state.get("error") or not state.get("scratchpad"):
        return state

    plan = state.get("plan")
    style_instruction = {
        "short":        "Write a concise 2-3 sentence answer.",
        "detailed":     "Write a thorough, well-structured answer with clear sections.",
        "step_by_step": "Write a clear step-by-step answer with numbered points.",
    }.get(plan.response_style if plan else "detailed", "Write a thorough answer.")

    scratchpad_text = "\n\n".join(state["scratchpad"])

    # count successful vs failed tools
    successful = [tc for tc in state["tool_calls"] if tc.success]
    failed     = [tc for tc in state["tool_calls"] if not tc.success]
    reliability_note = ""
    if failed:
        reliability_note = f"\nNote: {len(failed)} tool(s) failed — only use data from successful results."

    messages = [
        SystemMessage(content=f"""You are a research synthesizer. Your job is to combine tool results into one reliable, accurate answer.

Instructions:
- {style_instruction}
- Only use facts that appear in the tool results below.
- If results conflict, mention the discrepancy.
- Do NOT make up information not present in the results.
- Be clear about what is confirmed vs uncertain.{reliability_note}

FORMATTING RULES (strictly follow):
- Use markdown formatting in your response.
- Use ## for main headings, ### for sub-headings.
- Use **bold** for key terms and important facts.
- Use bullet points (-) or numbered lists where appropriate.
- Use ```language ... ``` code blocks for any code or technical content.
- Use > blockquotes for important notes or caveats.
- Keep paragraphs short and scannable.
"""),
        HumanMessage(content=(
            f"Original query: {state['query']}\n\n"
            f"Tool results collected ({len(successful)} successful, {len(failed)} failed):\n"
            f"{scratchpad_text}\n\n"
            "Now write the final synthesized answer:"
        )),
    ]

    try:
        response = llm.invoke(messages)
        # track synthesis tokens
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            u = state["token_usage"]
            u.agent_input  += response.usage_metadata.get("input_tokens", 0)
            u.agent_output += response.usage_metadata.get("output_tokens", 0)
        # override whatever plan_node set as final_answer with the synthesized version
        state["final_answer"] = response.content.strip()
    except Exception as e:
        # synthesis failed — keep whatever plan_node produced
        print(f"[Synthesize] Failed, keeping plan_node answer: {e}")

    return state


# ── Routers ───────────────────────────────────────────────────────────────────

def _after_planner_router(state: AgentState) -> str:
    """Route based on planner decision: tools needed or direct answer."""
    plan = state.get("plan")
    if plan and not plan.needs_tools:
        return "direct_answer"
    return "plan"


def _after_plan_router(state: AgentState) -> str:
    if state.get("done") or state.get("error"):
        return "synthesize"
    return "validate_tool"


def _after_check_router(state: AgentState) -> str:
    if state.get("done") or state.get("error"):
        return "synthesize"
    return "plan"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph() -> Any:
    g = StateGraph(AgentState)

    g.add_node("planner",       planner_node)
    g.add_node("direct_answer", direct_answer_node)
    g.add_node("plan",          plan_node)
    g.add_node("validate_tool", validate_tool_node)
    g.add_node("execute_tool",  execute_tool_node)
    g.add_node("check_done",    check_done_node)
    g.add_node("synthesize",    synthesize_node)

    g.set_entry_point("planner")

    # After planner: route to direct answer OR main agent loop
    g.add_conditional_edges("planner", _after_planner_router, {
        "direct_answer": "direct_answer",
        "plan":          "plan",
    })

    # Direct answer → done
    g.add_edge("direct_answer", "synthesize")

    # Main agent loop
    g.add_conditional_edges("plan", _after_plan_router, {
        "validate_tool": "validate_tool",
        "synthesize":    "synthesize",
    })
    g.add_edge("validate_tool", "execute_tool")
    g.add_edge("execute_tool",  "check_done")
    g.add_conditional_edges("check_done", _after_check_router, {
        "plan":       "plan",
        "synthesize": "synthesize",
    })
    g.add_edge("synthesize", END)

    return g.compile()


graph = build_graph()


# ── Public entry point ────────────────────────────────────────────────────────

def run_agent(query: str) -> AgentResponse:
    initial_state: AgentState = {
        "query":        query,
        "plan":         None,
        "token_usage":  TokenUsage(),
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
            plan=final_state.get("plan"),
            token_usage=final_state.get("token_usage"),
        )

    usage = final_state.get("token_usage")
    return AgentResponse(
        success=True,
        query=query,
        data=final_state["final_answer"],
        tool_calls=final_state["tool_calls"],
        iterations=final_state["iterations"],
        plan=final_state.get("plan"),
        token_usage=usage,
        summary=(
            f"[{final_state['plan'].query_type.upper()}] "
            f"Completed in {final_state['iterations']} iteration(s) | "
            f"{len(final_state['tool_calls'])} tool call(s) | "
            f"Tokens: {usage.total} total ({usage.total_input} in / {usage.total_output} out)"
            if final_state.get("plan") and usage else ""
        ),
    )
