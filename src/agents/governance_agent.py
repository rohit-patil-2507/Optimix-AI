from datetime import datetime
from pathlib import Path
import sys
from typing import TypedDict

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.a2a.schemas import (
    A2AMessage,
    DataPart,
    GovernanceAuditResult,
    OptimizationProposal,
    TaskResult,
    TaskSendParams,
    TaskStatus,
    TextPart,
)
from src.agents.ollama_client import call_local_ollama
from src.mcp.client_helper import call_mcp_tool

MIN_WEEKLY_BUDGET_INR = 100_000.0


class GovernanceState(TypedDict):
  proposal: dict
  policies: list[str]
  audit_result: dict


def fetch_policies_node(state: GovernanceState) -> GovernanceState:
  mcp_resp = call_mcp_tool(
      "fetch_compliance_rules",
      {
          "topic": (
              "channel concentration cap brand protection floor influencer"
              " guardrail weekly viability"
          )
      },
  )
  state["policies"] = mcp_resp.get("compliance_policies", [])
  return state


def evaluate_compliance_node(state: GovernanceState) -> GovernanceState:
  raw_proposal = state["proposal"]
  weeks = max(1, int(raw_proposal.get("duration_weeks", 1)))
  prop = OptimizationProposal(**raw_proposal)
  budget = prop.total_budget
  weekly_budget = budget / weeks
  alloc = prop.allocation
  seasonality = prop.seasonality_index
  est_units = int(round(prop.predicted_revenue / 2999.0))

  violations = []
  rule_scorecard = []

  # POL-05: Minimum Weekly Viability Floor (₹1,00,000/week)
  r5_ok = weekly_budget >= MIN_WEEKLY_BUDGET_INR - 1.0
  if not r5_ok:
    min_req = weeks * MIN_WEEKLY_BUDGET_INR
    max_weeks = int(budget // MIN_WEEKLY_BUDGET_INR)
    if max_weeks >= 1:
      rec = (
          f"Shorten duration to ≤ {max_weeks} week(s) or increase budget to"
          f" ≥ ₹{min_req:,.0f}."
      )
    else:
      rec = f"Increase budget to ≥ ₹{min_req:,.0f} (minimum ₹1,00,000/week)."
    violations.append(
        f"POL-05 Breach: Weekly pacing (₹{weekly_budget:,.0f}/week) is below"
        f" the ₹1,00,000/week viability floor. {rec}"
    )

  rule_scorecard.append({
      "Rule ID": "POL-05 (Weekly Viability Floor)",
      "Threshold": "≥ ₹1,00,000 / week",
      "Observed Values": f"₹{weekly_budget:,.0f} / week ({weeks} wks)",
      "Result": "PASS" if r5_ok else "FAIL",
  })

  max_channel_cap = round(0.45 * budget, 2)
  google_floor = round(min(50000.0, 0.40 * budget), 2)
  learning_floor = round(min(25000.0, 0.25 * budget), 2)

  inf_cap = (
      max_channel_cap
      if seasonality > 1.2
      else round(min(150000.0, max_channel_cap), 2)
  )

  bounds = {
      "meta": [learning_floor, max(learning_floor, max_channel_cap)],
      "google": [google_floor, max(google_floor, max_channel_cap)],
      "influencer": [learning_floor, max(learning_floor, inf_cap)],
  }

  r1_meta_ok = alloc.meta_spend <= max_channel_cap + 1.0
  r1_goog_ok = alloc.google_spend <= max_channel_cap + 1.0
  r1_inf_ok = alloc.influencer_spend <= max_channel_cap + 1.0

  if not r1_meta_ok:
    violations.append(
        f"Meta spend (₹{alloc.meta_spend:,.2f}) exceeds 45% cap"
        f" (₹{max_channel_cap:,.2f})."
    )
  if not r1_goog_ok:
    violations.append(
        f"Google spend (₹{alloc.google_spend:,.2f}) exceeds 45% cap"
        f" (₹{max_channel_cap:,.2f})."
    )
  if not r1_inf_ok:
    violations.append(
        f"Influencer spend (₹{alloc.influencer_spend:,.2f}) exceeds 45% cap"
        f" (₹{max_channel_cap:,.2f})."
    )

  rule_scorecard.append({
      "Rule ID": "POL-01 (45% Concentration Cap)",
      "Threshold": f"≤ ₹{max_channel_cap:,.0f} per channel",
      "Observed Values": (
          f"Meta: ₹{alloc.meta_spend:,.0f} | Google: ₹{alloc.google_spend:,.0f} |"
          f" Inf: ₹{alloc.influencer_spend:,.0f}"
      ),
      "Result": "PASS" if (r1_meta_ok and r1_goog_ok and r1_inf_ok) else "FAIL",
  })

  r2_ok = alloc.google_spend >= google_floor - 1.0
  if not r2_ok:
    violations.append(
        f"Google spend (₹{alloc.google_spend:,.2f}) violates ₹{google_floor:,.0f}"
        " AeroBuds brand search floor."
    )
  rule_scorecard.append({
      "Rule ID": "POL-02 (Google Brand Floor)",
      "Threshold": f"≥ ₹{google_floor:,.0f}",
      "Observed Values": f"Google: ₹{alloc.google_spend:,.0f}",
      "Result": "PASS" if r2_ok else "FAIL",
  })

  r3_ok = alloc.influencer_spend <= inf_cap + 1.0
  if not r3_ok:
    violations.append(
        f"Influencer spend (₹{alloc.influencer_spend:,.2f}) exceeds seasonal"
        f" cap (₹{inf_cap:,.2f} at {seasonality}x seasonality)."
    )
  rule_scorecard.append({
      "Rule ID": "POL-03 (Influencer Seasonal Guardrail)",
      "Threshold": f"≤ ₹{inf_cap:,.0f} (Seasonality {seasonality}x)",
      "Observed Values": f"Influencer: ₹{alloc.influencer_spend:,.0f}",
      "Result": "PASS" if r3_ok else "FAIL",
  })

  r4_ok = (alloc.meta_spend >= learning_floor - 1.0) and (
      alloc.influencer_spend >= learning_floor - 1.0
  )
  if alloc.meta_spend < learning_floor - 1.0:
    violations.append(
        f"Meta spend (₹{alloc.meta_spend:,.2f}) below ₹{learning_floor:,.0f}"
        " learning floor."
    )
  if alloc.influencer_spend < learning_floor - 1.0:
    violations.append(
        f"Influencer spend (₹{alloc.influencer_spend:,.2f}) below"
        f" ₹{learning_floor:,.0f} learning floor."
    )
  rule_scorecard.append({
      "Rule ID": "POL-04 (Learning Phase Floor)",
      "Threshold": f"≥ ₹{learning_floor:,.0f} per channel",
      "Observed Values": (
          f"Meta: ₹{alloc.meta_spend:,.0f} | Inf: ₹{alloc.influencer_spend:,.0f}"
      ),
      "Result": "PASS" if r4_ok else "FAIL",
  })

  approved = len(violations) == 0

  if approved:
    prompt = (
        "Write 1 crisp executive sentence approving this AeroBuds Pro ANC"
        " earbuds marketing plan:\n"
        f"Meta=₹{alloc.meta_spend:,.0f}, Google=₹{alloc.google_spend:,.0f}, "
        f"Influencer=₹{alloc.influencer_spend:,.0f}, Projected Paid Lift="
        f"₹{prop.predicted_revenue:,.0f} (~{est_units:,} units @ ₹2,999,"
        f" {prop.projected_roas}x Paid ROAS)."
    )
    try:
      llm_response = call_local_ollama(
          model="qwen2.5-coder:1.5b",
          prompt=prompt,
          temperature=0.1,
          max_tokens=55,
      )
    except Exception:
      llm_response = (
          "AeroBuds Pro ANC allocation approved under all enterprise brand"
          " safety, weekly viability, and concentration policies."
      )
  else:
    llm_response = (
        f"Pass rejected due to {len(violations)} policy violation(s). "
        "Updated channel bounds transmitted to Planning Agent."
    )

  audit = GovernanceAuditResult(
      approved=approved,
      violations=violations,
      updated_bounds=bounds,
      auditor_notes=(
          "; ".join(violations) if violations else "All 5 policies passed."
      ),
      final_summary=llm_response,
  )
  audit_dict = audit.model_dump()
  audit_dict["rule_scorecard"] = rule_scorecard
  audit_dict["retrieved_policies"] = state["policies"]
  audit_dict["timestamp"] = datetime.now().strftime("%H:%M:%S.%f")[:-3]

  state["audit_result"] = audit_dict
  return state


def run_governance_workflow(proposal_data: dict) -> dict:
  state: GovernanceState = {
      "proposal": proposal_data,
      "policies": [],
      "audit_result": {},
  }
  state = fetch_policies_node(state)
  state = evaluate_compliance_node(state)
  return state["audit_result"]


def handle_governance_a2a_task(params: TaskSendParams) -> TaskResult:
  proposal_data = {}
  for part in params.message.parts:
    if isinstance(part, DataPart):
      proposal_data = part.data
      break

  audit_dict = run_governance_workflow(proposal_data)

  return TaskResult(
      id=params.id,
      status=TaskStatus(
          state="completed",
          message=A2AMessage(
              role="agent",
              parts=[
                  TextPart(text=audit_dict["final_summary"]),
                  DataPart(data=audit_dict),
              ],
          ),
      ),
  )