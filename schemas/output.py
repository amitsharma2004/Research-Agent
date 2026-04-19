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
    note:        Optional[str] = None   # e.g. "tool validated before use"


class AgentError(BaseModel):
    code:    ErrorCode
    message: str
    detail:  Optional[str] = None


class AgentResponse(BaseModel):
    """Single structured response the agent always returns."""
    success:    bool
    query:      str
    data:       Optional[Any]            = None
    error:      Optional[AgentError]     = None
    tool_calls: List[ToolCall]           = Field(default_factory=list)
    iterations: int                      = 0
    summary:    Optional[str]            = None
