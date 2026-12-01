import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.mcp.server import (
    fetch_compliance_rules,
    query_campaign_sql,
    run_budget_optimizer,
)

_MCP_TOOL_REGISTRY = {
    "query_campaign_sql": query_campaign_sql,
    "run_budget_optimizer": run_budget_optimizer,
    "fetch_compliance_rules": fetch_compliance_rules,
}

_MCP_CACHE: dict[str, dict] = {}
_CACHEABLE_TOOLS = {"query_campaign_sql", "fetch_compliance_rules"}


def call_mcp_tool(tool_name: str, arguments: dict) -> dict:
  """Executes MCP v2 schema-validated tools with in-memory caching and FastMCP wrapper compatibility."""
  if tool_name in _CACHEABLE_TOOLS:
    cache_key = f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"
    if cache_key in _MCP_CACHE:
      return _MCP_CACHE[cache_key]

  tool_obj = _MCP_TOOL_REGISTRY.get(tool_name)
  if tool_obj is None:
    raise ValueError(f"Unknown MCP tool: {tool_name}")

  # Support both raw Python functions and FastMCP FunctionTool wrappers (.fn)
  callable_fn = getattr(tool_obj, "fn", tool_obj)
  raw_result = callable_fn(**arguments)

  parsed = (
      json.loads(raw_result) if isinstance(raw_result, str) else raw_result
  )

  if tool_name in _CACHEABLE_TOOLS:
    _MCP_CACHE[cache_key] = parsed

  return parsed