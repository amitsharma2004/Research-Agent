from pydantic import BaseModel, Field
from typing import Any, List, Optional
from enum import Enum


class ErrorCode(str, Enum):
    TOOL_NOT_FOUND       = "TOOL_NOT_FOUND"
    TOOL_VALIDATION_FAIL = "TOOL_VALIDATION_FAIL"
    HALLUCINATED_TOOL    = "HALLUCINATED_TOOL"
    MAX_ITERATIONS       = "MAX_ITERATIONS"
    LLM_ERROR            = "LLM_ERROR"
    PARSE_ERROR          = "PARSE_ERROR"


class ToolCall(BaseModel):
    tool_name:   str
    input:       dict
    output:      Any
    success:     bool
    error:       Optional[str] = None
    note:        Optional[str] = None


class AgentError(BaseModel):
    code:    ErrorCode
    message: str
    detail:  Optional[str] = None


class TokenUsage(BaseModel):
    """Token usage breakdown across all LLM calls in one query."""
    planner_input:      int = 0
    planner_output:     int = 0
    agent_input:        int = 0
    agent_output:       int = 0

    @property
    def total_input(self) -> int:
        return self.planner_input + self.agent_input

    @property
    def total_output(self) -> int:
        return self.planner_output + self.agent_output

    @property
    def total(self) -> int:
        return self.total_input + self.total_output

    def model_dump(self, **kwargs):
        d = super().model_dump(**kwargs)
        d["total_input"]  = self.total_input
        d["total_output"] = self.total_output
        d["total"]        = self.total
        return d


class QueryPlan(BaseModel):
    """Output of the planner (small model) — drives routing decisions."""
    query_type:     str
    response_style: str
    needs_tools:    bool
    tools_to_use:   List[str]
    reasoning:      str


class AgentResponse(BaseModel):
    """Single structured response the agent always returns."""
    success:        bool
    query:          str
    data:           Optional[Any]        = None
    error:          Optional[AgentError] = None
    tool_calls:     List[ToolCall]       = Field(default_factory=list)
    iterations:     int                  = 0
    summary:        Optional[str]        = None
    plan:           Optional[QueryPlan]  = None
    token_usage:    Optional[TokenUsage] = None
