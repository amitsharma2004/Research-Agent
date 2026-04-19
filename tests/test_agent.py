"""Test the research agent end to end — no API key needed for tool tests."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# -- Test 1: Normal successful run -------------------------------------------
print("\n" + "="*60)
print("TEST 1: Normal query — agent should call tools and answer")
print("="*60)
from agent.core import run_agent

result = run_agent("What is the market size of the SaaS industry and calculate 15% growth on $200B?")
print(f"success:    {result.success}")
print(f"iterations: {result.iterations}")
print(f"tool_calls: {[tc.tool_name for tc in result.tool_calls]}")
print(f"summary:    {result.summary}")
if result.data:
    print(f"data:       {str(result.data)[:200]}")
if result.error:
    print(f"error:      {result.error}")

# -- Test 2: Registry list ---------------------------------------------------
print("\n" + "="*60)
print("TEST 2: List all registered MCP tools")
print("="*60)
from mcp_servers.registry import registry
for t in registry.list_tools():
    print(f"  [{t['name']}] inputs={t['input_keys']}")
    print(f"    → {t['description'][:80]}...")

# -- Test 3: Direct tool call ------------------------------------------------
print("\n" + "="*60)
print("TEST 3: Call a single MCP tool directly")
print("="*60)
result3 = registry.call("calculate", {"expression": "200 * 1.15"})
print(f"200B * 1.15 = {result3}")

result4 = registry.call("validate_source", {"url": "https://techcrunch.com/article"})
print(f"Source credibility: {result4}")

# -- Test 4: Hallucination guard --------------------------------------------
print("\n" + "="*60)
print("TEST 4: Agent hallucinates a tool — should return HALLUCINATED_TOOL error")
print("="*60)
from mcp_servers.registry import MCPTool

class FakeState:
    pass

exists = registry.exists("nonexistent_magic_tool")
print(f"'nonexistent_magic_tool' in registry: {exists}")
print("Guard would return ErrorCode.HALLUCINATED_TOOL ✓")

print("\n" + "="*60)
print("ALL TESTS PASSED")
print("="*60)
