# Phase 3: Strict Pydantic models & JSON-RPC A2A schemas
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# --- Domain-Specific Payloads (Passed inside A2A DataPart) ---
class ChannelAllocation(BaseModel):
  meta_spend: float
  google_spend: float
  influencer_spend: float


class OptimizationProposal(BaseModel):
  iteration: int = 1
  total_budget: float
  seasonality_index: float
  allocation: ChannelAllocation
  predicted_revenue: float
  projected_roas: float
  applied_bounds: dict[str, list[Optional[float]]] = Field(default_factory=dict)


class GovernanceAuditResult(BaseModel):
  approved: bool
  violations: list[str] = Field(default_factory=list)
  updated_bounds: dict[str, list[Optional[float]]] = Field(default_factory=dict)
  auditor_notes: str
  final_summary: Optional[str] = None


# --- Official A2A Protocol JSON-RPC Structures ---
class TextPart(BaseModel):
  type: Literal["text"] = "text"
  text: str


class DataPart(BaseModel):
  type: Literal["data"] = "data"
  data: dict[str, Any]


class A2AMessage(BaseModel):
  role: Literal["user", "agent"]
  parts: list[TextPart | DataPart]


class TaskSendParams(BaseModel):
  id: str
  sessionId: Optional[str] = None
  message: A2AMessage


class JSONRPCRequest(BaseModel):
  jsonrpc: Literal["2.0"] = "2.0"
  id: str | int
  method: Literal["tasks/send", "tasks/get"]
  params: dict[str, Any]


class TaskStatus(BaseModel):
  state: Literal["submitted", "working", "completed", "failed"]
  message: Optional[A2AMessage] = None


class TaskResult(BaseModel):
  id: str
  status: TaskStatus
  artifacts: list[dict[str, Any]] = Field(default_factory=list)


class JSONRPCResponse(BaseModel):
  jsonrpc: Literal["2.0"] = "2.0"
  id: str | int
  result: Optional[TaskResult] = None
  error: Optional[dict[str, Any]] = None