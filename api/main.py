import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()  # loads .env from project root before anything else

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent.core import run_agent
from mcp_servers.registry import registry

app = FastAPI(title="Research Agent API", version="1.0.0")


class QueryRequest(BaseModel):
    query: str


@app.post("/research", response_model=dict)
def research(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = run_agent(req.query)
    return result.model_dump()


@app.get("/tools")
def list_tools():
    """See all registered MCP tools the agent can use."""
    return {"tools": registry.list_tools()}


@app.get("/health")
def health():
    return {"status": "ok", "registered_tools": len(registry.list_tools())}
