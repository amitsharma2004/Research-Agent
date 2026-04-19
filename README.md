# Research Agent MVP

LangChain + LangGraph + MCP Registry  
Autonomous research agent with hallucination guard and structured output.

## Architecture

```
User query
    │
    ▼
[plan_node]          ← LLM reads MCP registry, decides which tool to call
    │
    ▼
[validate_tool_node] ← GUARD: tool must exist in registry, inputs must match
    │                  if not → HALLUCINATED_TOOL error returned cleanly
    ▼
[execute_tool_node]  ← runs the MCP tool
    │
    ▼
[check_done_node]    ← max iterations? stop. else loop back to plan.
    │
    ▼
[synthesize_node]    ← build final AgentResponse (always structured JSON)
```

## Structured Output (always)

```json
{
  "success": true,
  "query": "...",
  "data": "...",
  "error": null,
  "tool_calls": [
    {
      "tool_name": "web_search",
      "input": {"query": "..."},
      "output": {...},
      "success": true,
      "note": "Tool validated and executed successfully"
    }
  ],
  "iterations": 3,
  "summary": "Completed in 3 iteration(s) using 3 tool call(s)."
}
```

On failure:
```json
{
  "success": false,
  "query": "...",
  "error": {
    "code": "HALLUCINATED_TOOL",
    "message": "Agent requested unknown tool: 'magic_search'",
    "detail": "Known tools: ['web_search', 'calculate', ...]"
  },
  "tool_calls": [...],
  "iterations": 1
}
```

## Setup

```bash
cp .env.example .env
# add your ANTHROPIC_API_KEY to .env

pip install langchain langchain-anthropic langgraph pydantic fastapi uvicorn python-dotenv httpx
```

## Run

```bash
# API server
cd api && uvicorn main:app --reload

# Direct test
python tests/test_agent.py
```

## API Endpoints

| Method | Path        | Purpose                        |
|--------|-------------|--------------------------------|
| POST   | /research   | Run the agent on a query       |
| GET    | /tools      | List all registered MCP tools  |
| GET    | /health     | Health check                   |

## Adding a New Tool

```python
# mcp_servers/tools.py mein add karo:

def _my_tool(param1: str) -> dict:
    # your logic here
    return {"result": "..."}

registry.register(MCPTool(
    name="my_tool",
    description="When to use this tool — the agent reads this to decide.",
    input_keys=["param1"],
    func=_my_tool,
))
```

That's it. The agent automatically picks it up on next run.

## Error Codes

| Code                  | Meaning                                      |
|-----------------------|----------------------------------------------|
| `HALLUCINATED_TOOL`   | Agent called a tool not in registry          |
| `TOOL_VALIDATION_FAIL`| Required input keys missing                  |
| `MAX_ITERATIONS`      | Agent looped too many times without finishing|
| `LLM_ERROR`           | LLM response couldn't be parsed as JSON      |
| `PARSE_ERROR`         | Output schema serialization failed           |
