import json
from pathlib import Path
import sys
import duckdb
import pandas as pd

try:
  from mcp.server.mcpserver import MCPServer
except ImportError:
  from mcp.server.fastmcp import FastMCP as MCPServer

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.core.data_generator import generate_historical_telemetry
from src.core.optimizer import optimize_budget

CSV_PATH = ROOT_DIR / "data" / "historical_campaigns.csv"

mcp = MCPServer("OptiMix-Enterprise-MCP-Server")

# Auto-upgrade CSV schema if 'market_event' or 'adstock_carryover' columns are missing
_needs_regen = not CSV_PATH.exists()
if not _needs_regen:
  _peek_df = pd.read_csv(CSV_PATH, nrows=2)
  if (
      "market_event" not in _peek_df.columns
      or "adstock_carryover" not in _peek_df.columns
  ):
    _needs_regen = True

if _needs_regen:
  _TELEMETRY_DF = generate_historical_telemetry(num_weeks=260, seed=42)
else:
  _TELEMETRY_DF = pd.read_csv(CSV_PATH)

_MEM_DUCKDB = duckdb.connect(":memory:")
_MEM_DUCKDB.register("campaigns", _TELEMETRY_DF)

_ENTERPRISE_POLICIES = [
    (
        "POL-01 (Channel Concentration Cap): No single marketing channel"
        " (Meta, Google, or Influencer) may exceed 45% of the total campaign"
        " budget."
    ),
    (
        "POL-02 (Brand Protection Floor): Google Search spend must remain at"
        " or above ₹50,000 total (scaled proportionally for micro-budgets) to"
        " defend AeroBuds Pro ANC branded search terms."
    ),
    (
        "POL-03 (Influencer Seasonal Guardrail): Tech Influencer spend is"
        " capped at ₹1,50,000 during standard periods (seasonality <= 1.2x) and"
        " unlocks up to the 45% concentration cap during peak festive surges"
        " (> 1.2x)."
    ),
    (
        "POL-04 (Minimum Viable Learning Floor): Every active channel must"
        " receive at least ₹25,000 (scaled proportionally for micro-budgets) to"
        " exit ad-platform learning phases."
    ),
]


@mcp.tool()
def query_campaign_sql(sql_query: str) -> str:
  """Executes read-only analytical SQL queries against the in-memory 260-week DuckDB warehouse."""
  cleaned = sql_query.strip().rstrip(";")
  if not cleaned.lower().startswith("select"):
    raise ValueError("Only read-only SELECT queries are permitted.")

  rows = _MEM_DUCKDB.execute(cleaned).fetchdf().to_dict(orient="records")
  return json.dumps(rows)


@mcp.tool()
def run_budget_optimizer(
    total_budget: float,
    seasonality: float = 1.0,
    meta_min: float = 0.0,
    meta_max: float | None = None,
    google_min: float = 0.0,
    google_max: float | None = None,
    influencer_min: float = 0.0,
    influencer_max: float | None = None,
) -> str:
  """Solves constrained non-linear budget allocation via KKT marginal-utility bisection."""
  result = optimize_budget(
      total_budget=total_budget,
      seasonality=seasonality,
      meta_bounds=(meta_min, meta_max),
      google_bounds=(google_min, google_max),
      influencer_bounds=(influencer_min, influencer_max),
  )
  return json.dumps(result)


@mcp.tool()
def fetch_compliance_rules(topic: str = "") -> str:
  """Retrieves enterprise marketing governance policies from the in-memory policy store."""
  return json.dumps({
      "topic_queried": topic,
      "compliance_policies": _ENTERPRISE_POLICIES,
  })


if __name__ == "__main__":
  mcp.run()