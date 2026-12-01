from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.a2a.schemas import JSONRPCRequest, JSONRPCResponse, TaskSendParams
from src.agents.governance_agent import handle_governance_a2a_task
from src.agents.quant_agent import handle_quant_a2a_task
from src.core.ml_explainer import get_ml_explainer
from src.core.project_copilot import get_project_copilot

CARDS_DIR = ROOT_DIR / "docs" / "agent_cards"
TASK_HISTORY: list[dict] = []


@asynccontextmanager
async def lifespan(_app: FastAPI):
  # Pre-warm ML Explainer and AST Codebase Copilot on server startup
  try:
    get_ml_explainer()
  except Exception:
    pass
  try:
    get_project_copilot()
  except Exception:
    pass
  yield


app = FastAPI(
    title="OptiMix AI — A2A JSON-RPC 2.0 & Copilot Gateway",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CopilotQuery(BaseModel):
  question: str
  chat_history: list[dict] = []
  live_context: dict | None = None
  language: str | None = None


def _load_agent_card(filename: str, fallback: dict) -> dict:
  card_path = CARDS_DIR / filename
  if card_path.exists():
    try:
      return json.loads(card_path.read_text(encoding="utf-8"))
    except Exception:
      pass
  return fallback


@app.get("/health")
async def health_check():
  return {"status": "ok", "service": "OptiMix AI A2A Gateway"}


@app.get("/quant/.well-known/agent.json")
async def get_quant_agent_card():
  return _load_agent_card(
      "quant_modeler_card.json",
      {
          "name": "QuantModelerAgent",
          "version": "1.0",
          "description": (
              "Quantitative marketing mix optimizer using KKT marginal-utility"
              " bisection, in-memory DuckDB via MCP v2, and Adstock Ridge ML."
          ),
          "url": "http://127.0.0.1:8000/quant/a2a",
      },
  )


@app.get("/governance/.well-known/agent.json")
async def get_governance_agent_card():
  return _load_agent_card(
      "governance_auditor_card.json",
      {
          "name": "GovernanceAuditorAgent",
          "version": "1.0",
          "description": (
              "Enterprise brand-safety and compliance auditor enforcing"
              " POL-01 through POL-05 guardrails."
          ),
          "url": "http://127.0.0.1:8000/governance/a2a",
      },
  )


@app.post("/quant/a2a")
async def quant_a2a_endpoint(rpc_req: JSONRPCRequest):
  try:
    params = TaskSendParams(**rpc_req.params)
    task_result = handle_quant_a2a_task(params)
    TASK_HISTORY.append({
        "target": "QuantModelerAgent",
        "request": rpc_req.model_dump(),
        "response": task_result.model_dump(),
    })
    return JSONRPCResponse(id=rpc_req.id, result=task_result).model_dump()
  except Exception as e:
    return {
        "jsonrpc": "2.0",
        "id": rpc_req.id,
        "error": {"code": -32000, "message": str(e)},
    }


@app.post("/governance/a2a")
async def governance_a2a_endpoint(rpc_req: JSONRPCRequest):
  try:
    params = TaskSendParams(**rpc_req.params)
    task_result = handle_governance_a2a_task(params)
    TASK_HISTORY.append({
        "target": "GovernanceAuditorAgent",
        "request": rpc_req.model_dump(),
        "response": task_result.model_dump(),
    })
    return JSONRPCResponse(id=rpc_req.id, result=task_result).model_dump()
  except Exception as e:
    return {
        "jsonrpc": "2.0",
        "id": rpc_req.id,
        "error": {"code": -32000, "message": str(e)},
    }


@app.get("/a2a/logs")
async def get_a2a_logs():
  return {"logs": TASK_HISTORY}


@app.post("/a2a/logs/clear")
async def clear_a2a_logs():
  TASK_HISTORY.clear()
  return {"status": "cleared"}


@app.post("/copilot/ask")
async def ask_project_copilot(payload: CopilotQuery):
  copilot = get_project_copilot()
  answer = copilot.answer_query(
      question=payload.question,
      chat_history=payload.chat_history,
      live_context=payload.live_context,
      language=payload.language,
  )
  return {"answer": answer}


if __name__ == "__main__":
  uvicorn.run(
      "src.a2a.server:app",
      host="127.0.0.1",
      port=8000,
      reload=False,
  )