"""
MCP Registry
------------
Har tool yahan register hota hai.
Agent pehle is registry se tool list fetch karta hai,
phir apne reasoning mein decide karta hai konsa use karna hai.

Agar agent kisi aisa tool ko call kare jo is list mein nahi —
wo HALLUCINATED_TOOL error ban jaata hai (registry hi guard hai).
"""

from dataclasses import dataclass, field
from typing import Callable, Any, Dict, List, Optional


@dataclass
class MCPTool:
    name:        str
    description: str          # Agent is description se samajhta hai tool ka purpose
    input_keys:  List[str]    # Required keys in the input dict
    func:        Callable     # Actual implementation


class MCPRegistry:
    def __init__(self):
        self._tools: Dict[str, MCPTool] = {}

    def register(self, tool: MCPTool):
        self._tools[tool.name] = tool
        print(f"[Registry] Registered tool: {tool.name!r}")

    def list_tools(self) -> List[Dict]:
        """Agent ke liye: name + description + input_keys"""
        return [
            {
                "name":        t.name,
                "description": t.description,
                "input_keys":  t.input_keys,
            }
            for t in self._tools.values()
        ]

    def get(self, name: str) -> Optional[MCPTool]:
        return self._tools.get(name)

    def exists(self, name: str) -> bool:
        return name in self._tools

    def call(self, name: str, inputs: dict) -> Any:
        tool = self.get(name)
        if tool is None:
            raise ValueError(f"Tool '{name}' not found in registry")
        missing = [k for k in tool.input_keys if k not in inputs]
        if missing:
            raise ValueError(f"Tool '{name}' missing inputs: {missing}")
        return tool.func(**inputs)


# ── Global singleton ──────────────────────────────────────────────────────────
registry = MCPRegistry()
