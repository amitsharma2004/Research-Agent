import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import markdown as md
from agent.core import run_agent
from mcp_servers.registry import registry

app = FastAPI(title="Research Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


@app.post("/research", response_model=dict)
def research(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = run_agent(req.query)
    return result.model_dump()


@app.post("/research/preview", response_class=HTMLResponse)
def research_preview(req: QueryRequest):
    """Same as /research but returns a formatted HTML page for browser preview."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = run_agent(req.query)
    data   = result.model_dump()

    # answer text — convert markdown → HTML
    answer_md   = data.get("data") or ""
    answer_html = md.markdown(answer_md, extensions=["extra", "nl2br"])

    # plan badge
    plan = data.get("plan") or {}
    plan_html = ""
    if plan:
        needs_tools = plan.get("needs_tools", False)
        tools_used  = ", ".join(plan.get("tools_to_use") or []) or "none"
        plan_html = f"""
        <div class="plan">
          <span class="badge type">{plan.get('query_type','—')}</span>
          <span class="badge style">{plan.get('response_style','—')}</span>
          <span class="badge tools">tools: {tools_used}</span>
          <p class="reasoning">💡 {plan.get('reasoning','')}</p>
        </div>"""

    # token usage bar
    usage     = data.get("token_usage") or {}
    usage_html = ""
    if usage:
        total = usage.get("total", 0)
        usage_html = f"""
        <div class="tokens">
          <strong>Token Usage</strong>
          <table>
            <tr><td>Planner</td><td>{usage.get('planner_input',0)} in</td><td>{usage.get('planner_output',0)} out</td></tr>
            <tr><td>Agent</td><td>{usage.get('agent_input',0)} in</td><td>{usage.get('agent_output',0)} out</td></tr>
            <tr class="total"><td><strong>Total</strong></td><td><strong>{usage.get('total_input',0)} in</strong></td><td><strong>{usage.get('total_output',0)} out = {total}</strong></td></tr>
          </table>
        </div>"""

    # tool calls timeline
    tool_calls    = data.get("tool_calls") or []
    tools_html    = ""
    if tool_calls:
        items = ""
        for tc in tool_calls:
            status = "✅" if tc.get("success") else "❌"
            items += f"<li>{status} <code>{tc['tool_name']}</code> — input: <code>{tc['input']}</code></li>"
        tools_html = f"<div class='tool-calls'><strong>Tool Calls</strong><ul>{items}</ul></div>"

    # success / error
    if not data.get("success"):
        err   = data.get("error") or {}
        body  = f"<div class='error'>❌ <strong>{err.get('code','ERROR')}</strong>: {err.get('message','')}<br><small>{err.get('detail','')}</small></div>"
    else:
        body  = f"<div class='answer'>{answer_html}</div>"

    summary = data.get("summary", "")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Research Agent</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #0f1117; color: #e2e8f0; padding: 2rem; line-height: 1.7; }}
    .container {{ max-width: 860px; margin: 0 auto; }}
    h1 {{ font-size: 1.1rem; color: #94a3b8; margin-bottom: 1.5rem; }}
    .query {{ background: #1e293b; border-left: 3px solid #6366f1;
              padding: 1rem 1.2rem; border-radius: 6px; margin-bottom: 1.2rem;
              font-size: 1.05rem; color: #c7d2fe; }}
    .plan {{ display: flex; flex-wrap: wrap; gap: .5rem; align-items: center;
             margin-bottom: 1rem; }}
    .badge {{ padding: .25rem .7rem; border-radius: 999px; font-size: .78rem;
              font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
    .badge.type  {{ background: #312e81; color: #a5b4fc; }}
    .badge.style {{ background: #164e63; color: #67e8f9; }}
    .badge.tools {{ background: #14532d; color: #86efac; }}
    .reasoning {{ font-size: .82rem; color: #64748b; margin-top: .4rem; width: 100%; }}
    .answer {{ background: #1e293b; padding: 1.5rem; border-radius: 8px;
               margin-bottom: 1.2rem; }}
    .answer h1,.answer h2,.answer h3 {{ color: #a5b4fc; margin: 1rem 0 .5rem; }}
    .answer p  {{ margin-bottom: .8rem; }}
    .answer ul,.answer ol {{ padding-left: 1.5rem; margin-bottom: .8rem; }}
    .answer li {{ margin-bottom: .3rem; }}
    .answer code {{ background: #0f172a; padding: .15rem .4rem; border-radius: 4px;
                    font-size: .88rem; color: #f472b6; }}
    .answer pre  {{ background: #0f172a; padding: 1rem; border-radius: 6px;
                    overflow-x: auto; margin-bottom: .8rem; }}
    .answer strong {{ color: #e2e8f0; }}
    .answer blockquote {{ border-left: 3px solid #475569; padding-left: 1rem;
                          color: #94a3b8; margin: .8rem 0; }}
    .tool-calls {{ background: #1e293b; padding: 1rem 1.2rem; border-radius: 8px;
                   margin-bottom: 1rem; font-size: .88rem; }}
    .tool-calls ul {{ padding-left: 1.2rem; margin-top: .5rem; }}
    .tool-calls li {{ margin-bottom: .3rem; color: #94a3b8; }}
    .tool-calls code {{ background: #0f172a; padding: .1rem .35rem; border-radius: 3px;
                        color: #f472b6; font-size: .82rem; }}
    .tokens {{ background: #1e293b; padding: 1rem 1.2rem; border-radius: 8px;
               margin-bottom: 1rem; font-size: .85rem; }}
    .tokens table {{ width: 100%; border-collapse: collapse; margin-top: .5rem; }}
    .tokens td {{ padding: .3rem .6rem; color: #94a3b8; }}
    .tokens tr.total td {{ color: #e2e8f0; border-top: 1px solid #334155; }}
    .summary {{ font-size: .82rem; color: #475569; margin-top: 1rem; }}
    .error {{ background: #450a0a; border: 1px solid #7f1d1d; padding: 1rem 1.2rem;
              border-radius: 8px; color: #fca5a5; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>🔬 Research Agent</h1>
    <div class="query">"{req.query}"</div>
    {plan_html}
    {body}
    {tools_html}
    {usage_html}
    <div class="summary">{summary}</div>
  </div>
</body>
</html>"""

    return HTMLResponse(content=html)


@app.get("/tools")
def list_tools():
    return {"tools": registry.list_tools()}


@app.get("/health")
def health():
    return {"status": "ok", "registered_tools": len(registry.list_tools())}
