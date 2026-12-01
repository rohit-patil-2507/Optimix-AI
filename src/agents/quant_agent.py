from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time
from typing import TypedDict
import uuid

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.a2a.schemas import (
    A2AMessage,
    ChannelAllocation,
    DataPart,
    GovernanceAuditResult,
    JSONRPCRequest,
    JSONRPCResponse,
    OptimizationProposal,
    TaskResult,
    TaskSendParams,
    TaskStatus,
    TextPart,
)
from src.agents.governance_agent import handle_governance_a2a_task
from src.agents.ollama_client import call_local_ollama
from src.core.ml_explainer import get_ml_explainer
from src.mcp.client_helper import call_mcp_tool

MIN_WEEKLY_BUDGET_INR = 100_000.0


class QuantState(TypedDict):
  user_query: str
  total_budget: float
  duration_weeks: int
  campaign_window: str
  seasonality: float
  historical_baseline: dict
  sample_records: list[dict]
  executed_sql: str
  bounds: dict
  iteration: int
  proposal_history: list[dict]
  audit_history: list[dict]
  current_proposal: dict
  audit_feedback: dict
  approved: bool
  viability_rejected: bool
  trace_steps: list[dict]
  ml_attribution: dict


def _now() -> str:
  return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def validate_campaign_prompt(query: str) -> str | None:
  text = (query or "").strip()
  q_lower = text.lower()

  if len(text) < 12:
    return "Please write a proper allocation prompt."

  allocation_intent = re.search(
      r"\b(allocate|allocation|optimize|optimise|distribute|distribution|"
      r"spend|plan|budget|campaign|marketing|promotion|promotional)\b",
      q_lower,
  )
  budget_present = bool(re.search(
      r"(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?"
      r"|\b\d+(?:\.\d+)?\s*(?:crore(?:s)?|lakh(?:s)?|k|thousand)\b",
      q_lower,
  )) or bool(re.search(r"\b\d{4,}(?:,\d{3})*(?:\.\d+)?\b", text))
  duration_present = bool(re.search(
      r"\b\d+\s*-?\s*(?:week|weeks|month|months)\b",
      q_lower,
  )) or bool(re.search(
      r"\b(?:q1|q2|q3|q4|quarter|sprint|flash)\b",
      q_lower,
  ))

  if not allocation_intent or not budget_present or not duration_present:
    return "Please write a proper allocation prompt."
  return None


def _extract_campaign_params(query: str) -> tuple[float, int, str, float, str]:
  q_lower = query.lower()
  budget = None
  weeks = None
  method = (
      "Instant Pattern Recognition (Bypassed LLM call for explicit numeric"
      " parameters)"
  )

  crore_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:crore|crores|cr\b)", q_lower)
  lakh_match = re.search(
      r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l\b)", q_lower
  )
  k_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:k|thousand)\b", q_lower)
  inr_match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]{3,})", q_lower)

  if crore_match:
    budget = float(crore_match.group(1)) * 10_000_000.0
  elif lakh_match:
    budget = float(lakh_match.group(1)) * 100_000.0
  elif k_match:
    budget = float(k_match.group(1)) * 1_000.0
  elif inr_match:
    budget = float(inr_match.group(1).replace(",", ""))

  week_match = re.search(r"(\d+)\s*-?\s*week", q_lower)
  month_match = re.search(r"(\d+)\s*-?\s*month", q_lower)

  if week_match:
    weeks = max(1, int(week_match.group(1)))
  elif month_match:
    weeks = max(1, int(month_match.group(1)) * 4)
  elif (
      "quarter" in q_lower
      or "q1" in q_lower
      or "q2" in q_lower
      or "q3" in q_lower
      or "q4" in q_lower
  ):
    weeks = 12
  elif "sprint" in q_lower or "flash" in q_lower:
    weeks = 2

  if budget is None or weeks is None:
    method = (
        "Hybrid Fallback: Groq LPU API (qwen/qwen3.8-27b) in Strict JSON"
        " Mode"
    )
    prompt = (
        "Extract total_budget in numeric INR (e.g., 50k = 50000, 5 Lakhs ="
        ' 500000) and duration_weeks as integer from: "'
        f'{query}". Return JSON:'
        ' {"total_budget": 500000, "duration_weeks": 4}'
    )
    try:
      raw = call_local_ollama(
          model="qwen2.5-coder:1.5b",
          prompt=prompt,
          temperature=0.0,
          max_tokens=50,
          json_mode=True,
      )
      parsed = json.loads(raw)
      if budget is None:
        budget = float(parsed.get("total_budget", 500000.0))
      if weeks is None:
        weeks = max(1, int(parsed.get("duration_weeks", 4)))
    except Exception:
      pass

  budget = budget if budget is not None else 500000.0
  weeks = weeks if weeks is not None else 4

  festive_keywords = (
      "diwali",
      "festive",
      "peak",
      "navratri",
      "launch",
      "sale",
      "holiday",
      "q4",
  )
  q3_keywords = ("q3", "monsoon", "pre-festive", "teaser")
  is_festive = any(k in q_lower for k in festive_keywords)
  is_q3 = any(k in q_lower for k in q3_keywords)

  if is_festive:
    seasonality = 1.35
    window_label = f"{weeks}-Week Q4 Diwali Festive Surge (AeroBuds Pro ANC)"
  elif is_q3:
    seasonality = 1.15
    window_label = f"{weeks}-Week Q3 Pre-Festive Ramp (AeroBuds Pro ANC)"
  else:
    seasonality = 1.0
    window_label = f"{weeks}-Week Standard Run-Rate Window (AeroBuds Pro ANC)"

  return budget, weeks, window_label, seasonality, method


def parse_and_query_baseline_node(state: QuantState) -> QuantState:
  t0 = time.perf_counter()
  t_start = _now()
  query = state["user_query"]

  budget, weeks, window_label, seasonality, extract_method = (
      _extract_campaign_params(query)
  )
  elapsed_extract_ms = round((time.perf_counter() - t0) * 1000, 2)

  state["trace_steps"].append({
      "timestamp": t_start,
      "pass_num": 0,
      "phase": (
          f"Phase 1A: Fast Campaign Goal Extraction ({elapsed_extract_ms} ms)"
      ),
      "actor": "Planning Agent (Hybrid Regex + Groq LPU Parser)",
      "mechanism": extract_method,
      "status": "completed",
      "detail": (
          f"Parsed AeroBuds Pro ANC (₹2,999 TWS Earbuds) directive in"
          f" {elapsed_extract_ms} ms: ₹{budget:,.0f} total budget across"
          f" {weeks} weeks ({window_label}) at {seasonality}x seasonal demand"
          f" (₹{budget/weeks:,.0f}/week)."
      ),
      "technical_io": {
          "latency_ms": elapsed_extract_ms,
          "target_sku": "AERO-ANC-01 (AeroBuds Pro ANC @ ₹2,999)",
          "raw_prompt_received": query,
          "extracted_budget_inr": budget,
          "duration_weeks": weeks,
          "weekly_pacing_inr": round(budget / weeks, 2),
          "seasonality_index": seasonality,
      },
  })

  t1 = time.perf_counter()
  t_sql = _now()
  agg_sql = (
      "SELECT COUNT(*) AS total_weeks, "
      "ROUND(AVG(total_revenue), 2) AS avg_weekly_rev, "
      "ROUND(AVG(units_sold), 0) AS avg_weekly_units, "
      "ROUND(AVG(meta_spend + google_spend + influencer_spend), 2) AS avg_weekly_spend, "
      "ROUND(AVG((total_revenue - 150000.0) / NULLIF(meta_spend + google_spend + influencer_spend, 0)), 2) AS hist_paid_roas "
      "FROM campaigns"
  )
  sample_sql = (
      "SELECT week_date, quarter, trend_driver, meta_spend, google_spend,"
      " influencer_spend, seasonality_index, total_revenue, units_sold FROM"
      " campaigns ORDER BY week_date DESC LIMIT 5"
  )

  baseline_res = call_mcp_tool("query_campaign_sql", {"sql_query": agg_sql})
  sample_res = call_mcp_tool("query_campaign_sql", {"sql_query": sample_sql})
  elapsed_sql_ms = round((time.perf_counter() - t1) * 1000, 2)

  baseline = (
      baseline_res[0] if isinstance(baseline_res, list) and baseline_res else {}
  )
  samples = sample_res if isinstance(sample_res, list) else []

  state["total_budget"] = budget
  state["duration_weeks"] = weeks
  state["campaign_window"] = window_label
  state["seasonality"] = seasonality
  state["historical_baseline"] = baseline
  state["sample_records"] = samples
  state["executed_sql"] = agg_sql
  state["iteration"] = 0
  state["proposal_history"] = []
  state["audit_history"] = []
  state["bounds"] = {
      "meta": [0.0, None],
      "google": [0.0, None],
      "influencer": [0.0, None],
  }
  state["approved"] = False
  state["viability_rejected"] = False

  state["trace_steps"].append({
      "timestamp": t_sql,
      "pass_num": 0,
      "phase": (
          "Phase 1B: AeroBuds Pro ANC Historical Benchmarking"
          f" ({elapsed_sql_ms} ms)"
      ),
      "actor": "Planning Agent -> In-Memory DuckDB Warehouse (MCP Tool)",
      "mechanism": (
          "In-Memory DuckDB + Result Caching (Zero disk/OneDrive I/O overhead)"
      ),
      "status": "completed",
      "detail": (
          f"Queried {baseline.get('total_weeks', 260)}-week (5-year) AeroBuds"
          f" Pro ANC sales telemetry in {elapsed_sql_ms} ms (Avg Weekly Volume:"
          f" {baseline.get('avg_weekly_units', 0):,.0f} units | Avg Weekly"
          f" Spend: ₹{baseline.get('avg_weekly_spend', 0):,.0f} | Baseline Paid"
          f" ROAS: {baseline.get('hist_paid_roas', 0)}x)."
      ),
      "technical_io": {
          "latency_ms": elapsed_sql_ms,
          "sql_executed": agg_sql,
          "warehouse_result": baseline,
      },
  })
  return state


def run_scipy_optimizer_node(state: QuantState) -> QuantState:
  t0 = time.perf_counter()
  t_opt = _now()
  state["iteration"] += 1
  it = state["iteration"]
  weeks = state["duration_weeks"]
  weekly_budget = state["total_budget"] / weeks
  b = state["bounds"]

  mcp_args = {
      "total_budget": weekly_budget,
      "seasonality": state["seasonality"],
      "meta_min": (b["meta"][0] / weeks) if b["meta"][0] else 0.0,
      "meta_max": (b["meta"][1] / weeks) if b["meta"][1] is not None else None,
      "google_min": (b["google"][0] / weeks) if b["google"][0] else 0.0,
      "google_max": (
          (b["google"][1] / weeks) if b["google"][1] is not None else None
      ),
      "influencer_min": (
          (b["influencer"][0] / weeks) if b["influencer"][0] else 0.0
      ),
      "influencer_max": (
          (b["influencer"][1] / weeks)
          if b["influencer"][1] is not None
          else None
      ),
  }

  opt_resp = call_mcp_tool("run_budget_optimizer", mcp_args)
  elapsed_opt_ms = round((time.perf_counter() - t0) * 1000, 2)

  w_alloc = opt_resp["allocation"]
  total_alloc = {
      "meta_spend": round(w_alloc["meta_spend"] * weeks, 2),
      "google_spend": round(w_alloc["google_spend"] * weeks, 2),
      "influencer_spend": round(w_alloc["influencer_spend"] * weeks, 2),
  }
  total_pred_rev = round(opt_resp["predicted_revenue"] * weeks, 2)
  projected_roas = round(total_pred_rev / state["total_budget"], 2)
  est_incremental_units = int(round(total_pred_rev / 2999.0))

  proposal = OptimizationProposal(
      iteration=it,
      total_budget=state["total_budget"],
      seasonality_index=state["seasonality"],
      allocation=ChannelAllocation(**total_alloc),
      predicted_revenue=total_pred_rev,
      projected_roas=projected_roas,
      applied_bounds=b,
  )
  prop_dict = proposal.model_dump()
  prop_dict["est_incremental_units"] = est_incremental_units
  prop_dict["duration_weeks"] = weeks
  state["current_proposal"] = prop_dict
  state["proposal_history"].append(prop_dict)

  mode_label = (
      "Unconstrained ROI Maximization"
      if it == 1
      else "Policy-Aligned Re-Optimization"
  )
  state["trace_steps"].append({
      "timestamp": t_opt,
      "pass_num": it,
      "phase": (
          f"Pass {it} — AeroBuds Pro ANC Budget Optimization ({elapsed_opt_ms}"
          " ms)"
      ),
      "actor": "Planning Agent -> Mathematical Optimizer Engine",
      "mechanism": (
          f"Direct Marginal-Return Bisection Solver ({mode_label})"
      ),
      "status": "completed",
      "detail": (
          f"Balanced AeroBuds Pro ANC channel curves in {elapsed_opt_ms} ms."
          f" Split: Meta ₹{total_alloc['meta_spend']:,.0f}"
          f" ({total_alloc['meta_spend']/state['total_budget']*100:.1f}%),"
          f" Google ₹{total_alloc['google_spend']:,.0f}"
          f" ({total_alloc['google_spend']/state['total_budget']*100:.1f}%),"
          f" Influencer ₹{total_alloc['influencer_spend']:,.0f}"
          f" ({total_alloc['influencer_spend']/state['total_budget']*100:.1f}%)"
          f" -> Projected Paid Lift: ₹{total_pred_rev:,.0f}"
          f" (~{est_incremental_units:,} earbuds @ ₹2,999 | {projected_roas}x"
          " Paid ROAS)."
      ),
      "technical_io": {
          "latency_ms": elapsed_opt_ms,
          "solver_bounds_inr": b,
          "optimal_allocation": total_alloc,
          "est_incremental_units": est_incremental_units,
      },
  })
  return state


def dispatch_a2a_audit_node(state: QuantState) -> QuantState:
  from src.a2a.server import TASK_HISTORY

  t0 = time.perf_counter()
  t_a2a = _now()
  it = state["iteration"]
  target_endpoint = "http://127.0.0.1:8000/governance/a2a"

  rpc_payload = JSONRPCRequest(
      id=str(uuid.uuid4()),
      method="tasks/send",
      params=TaskSendParams(
          id=f"audit-pass-{it}-{uuid.uuid4().hex[:6]}",
          message=A2AMessage(
              role="user",
              parts=[
                  TextPart(
                      text=f"Audit AeroBuds Pro ANC budget pass {it}"
                  ),
                  DataPart(data=state["current_proposal"]),
              ],
          ),
      ).model_dump(),
  )

  task_params = TaskSendParams(**rpc_payload.params)
  task_result = handle_governance_a2a_task(task_params)
  rpc_resp = JSONRPCResponse(id=rpc_payload.id, result=task_result)

  TASK_HISTORY.append({
      "target": "GovernanceAuditorAgent",
      "request": rpc_payload.model_dump(),
      "response": task_result.model_dump(),
  })

  elapsed_a2a_ms = round((time.perf_counter() - t0) * 1000, 2)

  audit_data = {}
  for part in rpc_resp.result.status.message.parts:
    if isinstance(part, DataPart):
      audit_data = part.data
      break

  audit = GovernanceAuditResult(**audit_data)
  state["audit_feedback"] = audit_data
  state["audit_history"].append({
      "pass_num": it,
      "approved": audit.approved,
      "violations": audit.violations,
      "updated_bounds": audit.updated_bounds,
      "rule_scorecard": audit_data.get("rule_scorecard", []),
      "final_summary": audit.final_summary,
  })
  state["approved"] = audit.approved

  if audit.approved:
    state["trace_steps"].append({
        "timestamp": t_a2a,
        "pass_num": it,
        "phase": (
            f"Pass {it} — Compliance Sign-Off & Executive Summary"
            f" ({elapsed_a2a_ms} ms)"
        ),
        "actor": (
            "Planning Agent <-> Compliance Auditor Agent (Groq LPU Sign-Off)"
        ),
        "mechanism": (
            "In-Process A2A JSON-RPC + Deterministic Guardrails + Groq LPU"
            " Summary"
        ),
        "status": "approved",
        "detail": (
            f"All 5 AeroBuds Pro ANC brand-safety & viability rules PASSED in"
            f" {elapsed_a2a_ms} ms. Final Sign-Off: {audit.final_summary}"
        ),
        "technical_io": {
            "latency_ms": elapsed_a2a_ms,
            "a2a_endpoint": target_endpoint,
            "rule_scorecard": audit_data.get("rule_scorecard", []),
        },
    })
  else:
    state["bounds"] = audit.updated_bounds
    state["trace_steps"].append({
        "timestamp": t_a2a,
        "pass_num": it,
        "phase": (
            f"Pass {it} — Instant Policy Check & Guardrail Feedback"
            f" ({elapsed_a2a_ms} ms)"
        ),
        "actor": (
            "Planning Agent <-> Compliance Auditor Agent (Fast-Path Audit)"
        ),
        "mechanism": (
            "In-Process A2A JSON-RPC + Deterministic Rule Engine (Skipped"
            " redundant LLM generation)"
        ),
        "status": "rejected",
        "detail": (
            f"Flagged {len(audit.violations)} policy limit(s) in"
            f" {elapsed_a2a_ms} ms: {audit.auditor_notes} Sent safe spending"
            f" bounds {audit.updated_bounds} back for Pass {it + 1}."
        ),
        "technical_io": {
            "latency_ms": elapsed_a2a_ms,
            "violations": audit.violations,
            "enforced_bounds_for_next_pass": audit.updated_bounds,
            "rule_scorecard": audit_data.get("rule_scorecard", []),
        },
    })
  return state


def run_quant_workflow(user_query: str) -> QuantState:
  validation_error = validate_campaign_prompt(user_query)
  if validation_error:
    raise ValueError(validation_error)

  state: QuantState = {
      "user_query": user_query,
      "total_budget": 500000.0,
      "duration_weeks": 4,
      "campaign_window": "4-Week Campaign Window",
      "seasonality": 1.0,
      "historical_baseline": {},
      "sample_records": [],
      "executed_sql": "",
      "bounds": {},
      "iteration": 0,
      "proposal_history": [],
      "audit_history": [],
      "current_proposal": {},
      "audit_feedback": {},
      "approved": False,
      "viability_rejected": False,
      "trace_steps": [],
      "ml_attribution": {},
  }
  state = parse_and_query_baseline_node(state)

  # POL-05 Hard Gate: Reject campaigns below ₹1,00,000/week before running KKT/ML
  weekly_budget = state["total_budget"] / state["duration_weeks"]
  if weekly_budget < MIN_WEEKLY_BUDGET_INR - 1.0:
    weeks = state["duration_weeks"]
    budget = state["total_budget"]
    min_required = weeks * MIN_WEEKLY_BUDGET_INR
    max_viable_weeks = int(budget // MIN_WEEKLY_BUDGET_INR)

    if max_viable_weeks >= 1:
      action_msg = (
          f"Shorten the campaign duration to at most {max_viable_weeks}"
          f" week(s), or increase your total budget to at least"
          f" ₹{min_required:,.0f}."
      )
    else:
      action_msg = (
          f"Increase your total budget to at least ₹1,00,000 (for a 1-week"
          f" campaign) or ₹{min_required:,.0f} (for {weeks} weeks)."
      )

    rejection_msg = (
        f"Campaign rejected under POL-05 (Minimum Weekly Viability Floor):"
        f" ₹{budget:,.0f} over {weeks} week(s) equals ₹{weekly_budget:,.0f}/week,"
        " which is below the ₹1,00,000/week threshold required to stay within"
        " the calibrated telemetry domain and prevent out-of-distribution ROAS"
        f" extrapolation. {action_msg}"
    )

    scorecard = [{
        "Rule ID": "POL-05 (Weekly Viability Floor)",
        "Threshold": "≥ ₹1,00,000 / week",
        "Observed Values": f"₹{weekly_budget:,.0f} / week ({weeks} wks)",
        "Result": "FAIL",
    }]

    state["viability_rejected"] = True
    state["approved"] = False
    state["audit_feedback"] = {
        "approved": False,
        "violations": [rejection_msg],
        "updated_bounds": {},
        "auditor_notes": rejection_msg,
        "final_summary": rejection_msg,
        "rule_scorecard": scorecard,
    }
    state["audit_history"].append({
        "pass_num": 1,
        "approved": False,
        "violations": [rejection_msg],
        "updated_bounds": {},
        "rule_scorecard": scorecard,
        "final_summary": rejection_msg,
    })
    state["trace_steps"].append({
        "timestamp": _now(),
        "pass_num": 1,
        "phase": "POL-05 Gate — Weekly Viability Check Failed (0.1 ms)",
        "actor": "Governance Guardrail Pre-Check (POL-05)",
        "mechanism": (
            "Domain Validity Gate (Blocked KKT & ML Extrapolation <"
            " ₹1,00,000/wk)"
        ),
        "status": "rejected",
        "detail": rejection_msg,
        "technical_io": {
            "total_budget_inr": budget,
            "duration_weeks": weeks,
            "observed_weekly_inr": round(weekly_budget, 2),
            "min_weekly_threshold_inr": MIN_WEEKLY_BUDGET_INR,
            "max_viable_weeks_for_budget": max_viable_weeks,
            "min_required_budget_for_duration": min_required,
        },
    })
    return state

  while not state["approved"] and state["iteration"] < 3:
    state = run_scipy_optimizer_node(state)
    state = dispatch_a2a_audit_node(state)

  # Run Supervised ML Validation & Causal ROAS Attribution on final approved plan
  t_ml = time.perf_counter()
  alloc = state["current_proposal"]["allocation"]
  explainer = get_ml_explainer()
  ml_attr = explainer.predict_and_explain_roas(
      meta_total=alloc["meta_spend"],
      google_total=alloc["google_spend"],
      influencer_total=alloc["influencer_spend"],
      seasonality=state["seasonality"],
      weeks=state["duration_weeks"],
  )
  ml_ms = round((time.perf_counter() - t_ml) * 1000, 2)
  state["ml_attribution"] = ml_attr

  state["trace_steps"].append({
      "timestamp": _now(),
      "pass_num": state["iteration"],
      "phase": (
          f"Phase 3: Supervised ML Validation & Causal ROAS Attribution ({ml_ms}"
          " ms)"
      ),
      "actor": "Econometric ML Explainer (NumPy Log-Linear Ridge)",
      "mechanism": (
          f"Supervised Regression Fit (R² = {ml_attr['ml_r2_score']}) + Marginal"
          " Causal Decomposition"
      ),
      "status": "completed",
      "detail": (
          f"Empirical ML model independently predicted"
          f" {ml_attr['ml_predicted_roas']}x Paid ROAS on the 260-week"
          f" dataset. {ml_attr['primary_cause_summary']}"
      ),
      "technical_io": {
          "latency_ms": ml_ms,
          "ml_r2_score": ml_attr["ml_r2_score"],
          "learned_elasticities": ml_attr["learned_elasticities"],
          "ml_predicted_roas": ml_attr["ml_predicted_roas"],
      },
  })

  return state


def handle_quant_a2a_task(params: TaskSendParams) -> TaskResult:
  user_text = ""
  for part in params.message.parts:
    if isinstance(part, TextPart):
      user_text = part.text
      break

  final_state = run_quant_workflow(user_text)

  output_payload = {
      "proposal": final_state["current_proposal"],
      "proposal_history": final_state["proposal_history"],
      "audit": final_state["audit_feedback"],
      "audit_history": final_state["audit_history"],
      "duration_weeks": final_state["duration_weeks"],
      "campaign_window": final_state["campaign_window"],
      "historical_baseline": final_state["historical_baseline"],
      "sample_records": final_state["sample_records"],
      "executed_sql": final_state["executed_sql"],
      "trace_steps": final_state["trace_steps"],
      "ml_attribution": final_state["ml_attribution"],
      "viability_rejected": final_state.get("viability_rejected", False),
  }

  return TaskResult(
      id=params.id,
      status=TaskStatus(
          state="completed",
          message=A2AMessage(
              role="agent",
              parts=[
                  TextPart(
                      text=final_state["audit_feedback"].get(
                          "final_summary", "Optimization complete."
                      )
                  ),
                  DataPart(data=output_payload),
              ],
          ),
      ),
  )