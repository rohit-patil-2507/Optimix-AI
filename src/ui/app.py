import time
import uuid
import re
import httpx
import os
from pathlib import Path
import sys
import threading
import time
import uvicorn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="OptiMix AI | AeroBuds Pro ANC Multi-Agent Marketing Mix",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

# Sync Streamlit Cloud Secrets into os.environ for backend agents/Groq client
for key in ("GROQ_API_KEY", "GROQ_MODEL"):
  if key in st.secrets and not os.environ.get(key):
    os.environ[key] = str(st.secrets[key])


@st.cache_resource
def start_embedded_a2a_server() -> bool:
  """Boots the FastAPI A2A & Copilot gateway once in a background thread."""
  try:
    if httpx.get("http://127.0.0.1:8000/health", timeout=1.0).status_code == 200:
      return True
  except Exception:
    pass

  def _run_uvicorn():
    from src.a2a.server import app as fastapi_app

    uvicorn.run(fastapi_app, host="127.0.0.1", port=8000, log_level="warning")

  thread = threading.Thread(target=_run_uvicorn, daemon=True)
  thread.start()

  for _ in range(30):
    try:
      if httpx.get("http://127.0.0.1:8000/health", timeout=1.0).status_code == 200:
        return True
    except Exception:
      time.sleep(0.25)
  return False


start_embedded_a2a_server()
st.html(
    """
    <script>
    (() => {
      const stateKey = "__optimixLenisGsap";
      const previousRuntime = window[stateKey];
      if (previousRuntime) {
        Promise.resolve(previousRuntime)
          .then((runtime) => runtime.destroy?.())
          .catch((error) => console.error("Could not stop the old scroll runtime.", error));
        delete window[stateKey];
      }
      document.documentElement.classList.remove(
        "lenis",
        "lenis-smooth",
        "lenis-stopped",
      );
      document.documentElement.style.removeProperty("scroll-behavior");
      document.body.style.removeProperty("overflow");
      document.getElementById("optimix-scroll-progress")?.remove();
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)

st.markdown(
    """
    <style>
    .sim-notice-banner {
        background-color: #fffbeb;
        border: 1px solid #f59e0b;
        border-left: 5px solid #d97706;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 12px;
        color: #78350f;
        font-size: 0.88rem;
        line-height: 1.45;
    }
    .product-banner {
        background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%);
        border: 1px solid #3b82f6;
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 14px;
        color: #f8fafc;
        font-size: 0.9rem;
    }
    .agent-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
        color: #f8fafc;
    }
    .agent-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 4px;
    }
    .agent-badge {
        display: inline-block;
        background-color: #065f46;
        color: #6ee7b7;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 12px;
        margin-bottom: 6px;
    }
    .agent-meta {
        font-size: 0.82rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .phase-box {
        border-left: 5px solid #2563eb;
        background-color: #f8fafc;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 12px;
        color: #0f172a;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .phase-box-rejected {
        border-left: 5px solid #dc2626;
        background-color: #fef2f2;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 12px;
        color: #7f1d1d;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .phase-box-approved {
        border-left: 5px solid #059669;
        background-color: #ecfdf5;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 12px;
        color: #064e3b;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .mech-pill {
        display: inline-block;
        background-color: #e2e8f0;
        color: #1e293b;
        font-family: monospace;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 4px;
        margin-top: 4px;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

A2A_BASE_URL = "http://127.0.0.1:8000"
UNIT_PRICE_INR = 2999.0


def predict_curve(
    spend_array: np.ndarray, coeff: float, power: float, seasonality: float
) -> np.ndarray:
  return coeff * (spend_array**power) * seasonality


def simulate_quarterly_governed_allocation(
    quarterly_budget: float, seasonality: float
) -> dict:
  weeks = 12
  weekly_budget = quarterly_budget / weeks
  max_cap_weekly = 0.45 * weekly_budget
  google_floor_weekly = min(50000.0, 0.40 * quarterly_budget) / weeks
  learning_floor_weekly = min(25000.0, 0.25 * quarterly_budget) / weeks

  inf_cap_total = (
      0.45 * quarterly_budget
      if seasonality > 1.2
      else min(150000.0, 0.45 * quarterly_budget)
  )
  inf_cap_weekly = inf_cap_total / weeks

  channels = [
      ("meta", 145.0, 0.62, learning_floor_weekly, max_cap_weekly),
      ("google", 135.0, 0.65, google_floor_weekly, max_cap_weekly),
      ("influencer", 95.0, 0.58, learning_floor_weekly, inf_cap_weekly),
  ]

  lam_lo, lam_hi = 1e-9, 1e6
  for _ in range(50):
    lam_mid = 0.5 * (lam_lo + lam_hi)
    s_sum = 0.0
    for _, coeff, alpha, lo, hi in channels:
      raw_s = (lam_mid / (seasonality * coeff * alpha)) ** (1.0 / (alpha - 1.0))
      s_sum += min(max(raw_s, lo), max(lo, hi))
    if s_sum > weekly_budget:
      lam_lo = lam_mid
    else:
      lam_hi = lam_mid

  lam_opt = 0.5 * (lam_lo + lam_hi)
  res = {}
  for name, coeff, alpha, lo, hi in channels:
    raw_s = (lam_opt / (seasonality * coeff * alpha)) ** (1.0 / (alpha - 1.0))
    w_s = min(max(raw_s, lo), max(lo, hi))
    res[name] = round(w_s * weeks, 2)

  diff = round(quarterly_budget - sum(res.values()), 2)
  res["meta"] = round(res["meta"] + diff, 2)

  inc_rev = (
      seasonality
      * (
          145.0 * ((res["meta"] / weeks) ** 0.62)
          + 135.0 * ((res["google"] / weeks) ** 0.65)
          + 95.0 * ((res["influencer"] / weeks) ** 0.58)
      )
      * weeks
  )
  res["paid_lift"] = round(inc_rev, 2)
  res["paid_roas"] = round(inc_rev / max(quarterly_budget, 1.0), 2)
  res["est_units"] = int(round(inc_rev / UNIT_PRICE_INR))
  return res


def build_architecture_diagram() -> go.Figure:
  nodes = {
      "User": (0.0, 0.52, "#475569", "D2C Brand Lead<br>(AeroBuds Pro ANC)"),
      "Quant": (
          0.30,
          0.80,
          "#2563eb",
          "QuantModelerAgent<br>(Hybrid + Groq/Ollama)",
      ),
      "MCP_Quant": (
          0.30,
          0.20,
          "#0d9488",
          "MCP Server v2<br>(DuckDB + KKT + Ridge ML)",
      ),
      "Gov": (
          0.70,
          0.80,
          "#7c3aed",
          "GovernanceAuditor<br>(Guardrails + LLM)",
      ),
      "MCP_Gov": (
          0.70,
          0.20,
          "#0d9488",
          "MCP Server v2<br>(Brand Safety Policies)",
      ),
      "Output": (
          1.0,
          0.52,
          "#059669",
          "Approved Pacing Plan<br>(& Causal ROAS XAI)",
      ),
  }

  edges = [
      ("User", "Quant", "1. Prompt", 0.0, 0.08),
      ("Quant", "MCP_Quant", "2. MCP Tool", -0.09, 0.0),
      ("Quant", "Gov", "3. A2A tasks/send", 0.0, 0.07),
      ("Gov", "MCP_Gov", "4. Policy Rules", 0.09, 0.0),
      ("Gov", "Quant", "5. Bounds Loop", 0.0, -0.07),
      ("Gov", "Output", "6. Final Sign-Off", 0.0, 0.08),
  ]

  fig = go.Figure()
  for src, dst, label, dx, dy in edges:
    x0, y0, _, _ = nodes[src]
    x1, y1, _, _ = nodes[dst]
    fig.add_trace(
        go.Scatter(
            x=[x0, x1],
            y=[y0, y1],
            mode="lines",
            line=dict(width=2, color="#94a3b8"),
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=(x0 + x1) / 2 + dx,
        y=(y0 + y1) / 2 + dy,
        text=f"<b>{label}</b>",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.85)",
        font=dict(size=10, color="#334155"),
    )

  for _, (x, y, color, text) in nodes.items():
    fig.add_trace(
        go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            marker=dict(
                size=34, color=color, line=dict(width=2, color="white")
            ),
            text=[text],
            textposition="bottom center",
            textfont=dict(size=11, color="#1e293b"),
            hoverinfo="text",
            showlegend=False,
        )
    )

  fig.update_layout(
      title=dict(
          text="Multi-Agent Negotiation & MCP Tool Topology",
          x=0.0,
          y=0.97,
          font=dict(size=14, color="#0f172a"),
      ),
      height=340,
      margin=dict(l=30, r=30, t=55, b=45),
      xaxis=dict(
          showgrid=False,
          zeroline=False,
          showticklabels=False,
          range=[-0.16, 1.16],
      ),
      yaxis=dict(
          showgrid=False,
          zeroline=False,
          showticklabels=False,
          range=[-0.05, 1.05],
      ),
      plot_bgcolor="rgba(0,0,0,0)",
      paper_bgcolor="rgba(0,0,0,0)",
  )
  return fig


# --- Header, Simulation Disclaimer & Product Context Banner ---
st.title(
    "OptiMix AI: Glass-Box Multi-Agent Marketing Mix & Governance System"
)
st.markdown(
    """
    <div class="sim-notice-banner">
        🔬 <b>Simulation-Based Architectural Showcase:</b> All campaign spend, revenue, and ROAS figures are generated via a calibrated synthetic econometric simulation. This application is built specifically to demonstrate production-grade, interoperable integration between the <b>Model Context Protocol (MCP v2)</b>, the <b>Agent-to-Agent (A2A) JSON-RPC 2.0 protocol</b>, constrained mathematical optimization, and explainable ML.
    </div>
    <div class="product-banner">
        🎧 <b>Simulated D2C Flagship SKU: AeroBuds Pro ANC (True Wireless ANC Earbuds • MRP ₹2,999 • SKU: AERO-ANC-01)</b> — 
        Modeled on <b>260 weeks (5 years)</b> of variable D2C sales telemetry featuring <b>Adstock carryover</b>, <b>marketplace sale surges</b>, and <b>competitor discount shocks</b>, validated by a <b>Supervised Ridge ML Model</b> with <b>Causal ROAS Attribution</b>.
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Styled AI Agent Mesh & Cache Controls ---
with st.sidebar:
  st.header("A2A Multi-Agent Mesh")
  st.caption(
      "Architecture Demo: End-to-End **MCP v2** + **A2A JSON-RPC** Protocol"
      " Integration (Simulation Environment)"
  )
  if st.button("Discover Active A2A Agents", use_container_width=True):
    try:
      with httpx.Client(timeout=5.0) as client:
        q_card = client.get(
            f"{A2A_BASE_URL}/quant/.well-known/agent.json"
        ).json()
        g_card = client.get(
            f"{A2A_BASE_URL}/governance/.well-known/agent.json"
        ).json()
      st.session_state["discovered_cards"] = (q_card, g_card)
    except Exception as e:
      st.error(f"A2A Gateway offline: {e}")

  if "discovered_cards" in st.session_state:
    q_card, g_card = st.session_state["discovered_cards"]
    st.markdown(
        f"""
        <div class="agent-card">
            <div class="agent-badge">● ACTIVE • A2A v{q_card.get('version', '1.0')}</div>
            <div class="agent-title">1. {q_card.get('name')}</div>
            <div class="agent-meta">
                <b>Models:</b> KKT Solver + Supervised Adstock Ridge ML<br>
                <b>MCP Tools:</b> In-Memory DuckDB (260 Wks), Optimizer<br>
                <b>Role:</b> Optimizes spend & attributes causal ROAS drivers.
            </div>
        </div>
        <div class="agent-card">
            <div class="agent-badge">● ACTIVE • A2A v{g_card.get('version', '1.0')}</div>
            <div class="agent-title">2. {g_card.get('name')}</div>
            <div class="agent-meta">
                <b>Inference:</b> Deterministic Guardrails + Groq/Ollama LLM<br>
                <b>MCP Tools:</b> Enterprise Policy Store<br>
                <b>Role:</b> Protects AeroBuds search brand terms and enforces channel caps.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  else:
    st.info(
        "Click **Discover Active A2A Agents** to inspect live Agent Cards."
    )

  st.divider()
  st.subheader("AeroBuds Pro ANC Brand Guardrails")
  st.markdown(
      "1. **45% Concentration Cap:** No ad platform > 45% of total budget.\n"
      "2. **Brand Search Floor:** Google Search ≥ ₹50,000 to block rival"
      " earbud bids.\n"
      "3. **Creator Guardrail:** Tech Influencers ≤ ₹1,50,000 unless peak"
      " festive surge (>1.2x).\n"
      "4. **Learning Phase Floor:** Every active channel ≥ ₹25,000.\n"
      "5. **Weekly Viability Floor (POL-05):** Total weekly pacing must be ≥"
      " ₹1,00,000/week."
  )

  st.divider()
  cached_count = len(st.session_state.get("pipeline_cache", {}))
  st.caption(
      f"Deterministic Result Cache: **{cached_count}** scenario(s) stored"
  )
  if cached_count > 0 and st.button(
      "Clear Scenario Cache", use_container_width=True
  ):
    st.session_state["pipeline_cache"] = {}
    st.toast("Scenario cache cleared.")

# --- Campaign Scenario Presets with Reliable State Sync ---
PRESETS = {
    "diwali": (
        "Optimize a ₹5,00,000 Diwali festive gifting campaign for AeroBuds Pro"
        " ANC earbuds over a 4-week peak window across Meta, Google, and"
        " Influencer channels."
    ),
    "quarterly": (
        "Allocate a ₹12,00,000 Q3 monsoon & pre-festive budget for AeroBuds Pro"
        " ANC over 12 weeks."
    ),
    "flash": (
        "Optimize a ₹3,00,000 festive edition launch sprint for AeroBuds Pro"
        " ANC over 2 weeks."
    ),
}

if "pipeline_cache" not in st.session_state:
  st.session_state["pipeline_cache"] = {}

if "active_directive" not in st.session_state:
  st.session_state["active_directive"] = PRESETS["diwali"]
  st.session_state["animate_prompt"] = True


def select_preset(preset_key: str):
  st.session_state["active_directive"] = PRESETS[preset_key]
  st.session_state["prompt_box"] = PRESETS[preset_key]
  st.session_state["animate_prompt"] = True


p1, p2, p3 = st.columns(3)
p1.button(
    "Q4 Diwali Earbuds Surge (₹5L • 4 Wks)",
    on_click=select_preset,
    args=("diwali",),
    use_container_width=True,
)
p2.button(
    "Q3 Pre-Festive Build (₹12L • 12 Wks)",
    on_click=select_preset,
    args=("quarterly",),
    use_container_width=True,
)
p3.button(
    "2-Week Festive Launch (₹3L • 2 Wks)",
    on_click=select_preset,
    args=("flash",),
    use_container_width=True,
)

col_input, col_btn = st.columns([5, 1])
with col_input:
  target_text = st.session_state["active_directive"]

  if st.session_state.get("animate_prompt", False):
    anim_slot = st.empty()
    for i in range(1, len(target_text) + 1, 3):
      anim_slot.text_input(
          "Campaign Directive",
          value=target_text[:i] + "▌",
          key=f"anim_frame_{i}",
          label_visibility="collapsed",
          disabled=True,
      )
      time.sleep(0.012)
    anim_slot.empty()
    st.session_state["animate_prompt"] = False
    st.session_state["prompt_box"] = target_text

  user_query = st.text_input(
      "Campaign Directive",
      key="prompt_box",
      label_visibility="collapsed",
  )
  st.session_state["active_directive"] = user_query

with col_btn:
  run_clicked = st.button(
      "Execute Pipeline", type="primary", use_container_width=True
  )

if run_clicked:
  active_prompt = user_query.strip()
  cache_key = active_prompt.lower()

  allocation_intent = any(
      word in active_prompt.lower()
      for word in (
          "allocate", "allocation", "optimize", "optimise", "distribute",
          "distribution", "spend", "plan", "budget", "campaign", "marketing",
          "promotion", "promotional",
      )
  )
  budget_present = bool(re.search(
      r"(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?"
      r"|\b\d+(?:\.\d+)?\s*(?:crore(?:s)?|lakh(?:s)?|k|thousand)\b",
      active_prompt.lower(),
  )) or bool(re.search(r"\b\d{4,}(?:,\d{3})*(?:\.\d+)?\b", active_prompt))
  duration_present = bool(re.search(
      r"\b\d+\s*-?\s*(?:week|weeks|month|months)\b",
      active_prompt.lower(),
  )) or bool(re.search(
      r"\b(?:q1|q2|q3|q4|quarter|sprint|flash)\b",
      active_prompt.lower(),
  ))

  if len(active_prompt) < 12 or not allocation_intent or not budget_present or not duration_present:
    st.warning("Please write a proper allocation prompt.")
  elif cache_key in st.session_state["pipeline_cache"]:
    t_cache_start = time.perf_counter()
    cached_entry = st.session_state["pipeline_cache"][cache_key]
    cache_ms = round((time.perf_counter() - t_cache_start) * 1000, 2)

    st.session_state["last_result"] = cached_entry["result"]
    st.session_state["a2a_logs"] = cached_entry["logs"]
    st.session_state["execution_mode"] = (
        f"⚡ Instant Memoized Cache Hit ({cache_ms} ms — Zero Redundant Compute)"
    )
  else:
    t_live_start = time.perf_counter()
    with st.spinner(
        f"Executing Multi-Agent Pipeline for: '{active_prompt}' ..."
    ):
      try:
        with httpx.Client(timeout=90.0) as client:
          client.post(f"{A2A_BASE_URL}/a2a/logs/clear")
          rpc_request = {
              "jsonrpc": "2.0",
              "id": str(uuid.uuid4()),
              "method": "tasks/send",
              "params": {
                  "id": f"ui-task-{uuid.uuid4().hex[:6]}",
                  "message": {
                      "role": "user",
                      "parts": [{"type": "text", "text": active_prompt}],
                  },
              },
          }
          resp = client.post(f"{A2A_BASE_URL}/quant/a2a", json=rpc_request)
          resp.raise_for_status()
          rpc_data = resp.json()
          logs_resp = client.get(f"{A2A_BASE_URL}/a2a/logs").json()

        if rpc_data.get("error"):
          err_msg = rpc_data["error"].get("message", "Unknown A2A Server Error")
          st.error(f"Backend Agent Error: {err_msg}")
        elif rpc_data.get("result"):
          live_ms = round((time.perf_counter() - t_live_start) * 1000, 1)
          result_payload = rpc_data["result"]["status"]["message"]["parts"][1][
              "data"
          ]
          a2a_logs_payload = logs_resp.get("logs", [])

          st.session_state["last_result"] = result_payload
          st.session_state["a2a_logs"] = a2a_logs_payload
          st.session_state["execution_mode"] = (
              f"Live Multi-Agent Execution ({live_ms} ms — Cached for Instant"
              " Replay)"
          )

          st.session_state["pipeline_cache"][cache_key] = {
              "result": result_payload,
              "logs": a2a_logs_payload,
          }
        else:
          st.error(f"Unexpected A2A response payload: {rpc_data}")
      except Exception as e:
        st.error(
            "Pipeline execution error. Verify FastAPI & Groq/Ollama are"
            f" running. Details: {e}"
        )

# --- Recruiter Showcase Workspace Tabs ---
tab_exec, tab_glassbox, tab_data, tab_telemetry, tab_copilot = st.tabs([
    "1. Executive Decision & Causal ROAS XAI",
    "2. Glass-Box Execution & Multi-Pass Audits",
    "3. AeroBuds Quarterly & Data Playbook",
    "4. A2A Protocol Telemetry",
    "5. Project Copilot Q&A",
])

with tab_exec:
  if "last_result" in st.session_state:
    data = st.session_state["last_result"]
    audit = data.get("audit", {})
    exec_badge = st.session_state.get("execution_mode", "")

    if exec_badge:
      st.caption(f"**Execution Telemetry:** {exec_badge}")

    if data.get("viability_rejected") or not data.get("proposal"):
      st.error(
          "🚫 **Campaign Blocked by POL-05 (Minimum Weekly Viability Floor)**\n\n"
          f"{audit.get('final_summary', 'Weekly spend is below ₹1,00,000/week.')}"
      )
      st.info(
          "Open **Tab 2 (Glass-Box Execution & Multi-Pass Audits)** to inspect"
          " the POL-05 compliance scorecard and exact threshold diagnostics."
      )
    else:
      proposal = data["proposal"]
      history = data.get("proposal_history", [proposal])
      ml_attr = data.get("ml_attribution", {})
      alloc = proposal["allocation"]
      weeks = data.get("duration_weeks", 4)
      window_label = data.get("campaign_window", f"{weeks}-Week Window")
      seasonality = proposal["seasonality_index"]
      budget = proposal["total_budget"]
      est_units = int(round(proposal["predicted_revenue"] / UNIT_PRICE_INR))

      st.success(
          f"**{window_label} ({weeks} Weeks) • Approved in"
          f" {proposal['iteration']} Pass(es):** {audit['final_summary']}"
      )

      m1, m2, m3, m4, m5 = st.columns(5)
      m1.metric("Total Budget", f"₹{budget:,.0f}", f"{weeks} Weeks")
      m2.metric(
          "Meta Ads",
          f"₹{alloc['meta_spend']:,.0f}",
          f"{(alloc['meta_spend']/budget)*100:.1f}% share",
      )
      m3.metric(
          "Google Search",
          f"₹{alloc['google_spend']:,.0f}",
          f"{(alloc['google_spend']/budget)*100:.1f}% share",
      )
      m4.metric(
          "Influencer",
          f"₹{alloc['influencer_spend']:,.0f}",
          f"{(alloc['influencer_spend']/budget)*100:.1f}% share",
      )
      m5.metric(
          "Projected Paid Lift",
          f"₹{proposal['predicted_revenue']:,.0f}",
          f"~{est_units:,} earbuds ({proposal['projected_roas']}x ROAS)",
      )

      st.divider()
      c_left, c_right = st.columns([1.15, 1.0], gap="large")

      with c_left:
        weekly_budget = budget / weeks
        spend_range = np.linspace(0, max(weekly_budget * 0.65, 80000), 100)
        fig = go.Figure()
        channels = [
            (
                "Meta Ads",
                145.0,
                0.62,
                alloc["meta_spend"] / weeks,
                "#1877F2",
                "top left",
            ),
            (
                "Google Search",
                135.0,
                0.65,
                alloc["google_spend"] / weeks,
                "#34A853",
                "top right",
            ),
            (
                "Tech Influencers",
                95.0,
                0.58,
                alloc["influencer_spend"] / weeks,
                "#E1306C",
                "bottom right",
            ),
        ]
        for name, coeff, power, w_opt, color, pos in channels:
          fig.add_trace(
              go.Scatter(
                  x=spend_range,
                  y=predict_curve(spend_range, coeff, power, seasonality),
                  mode="lines",
                  name=f"{name} (● = Optimal Spend)",
                  legendgroup=name,
                  line=dict(color=color, width=3),
              )
          )
          fig.add_trace(
              go.Scatter(
                  x=[w_opt],
                  y=[coeff * (w_opt**power) * seasonality],
                  mode="markers+text",
                  name=f"{name} Optimal",
                  legendgroup=name,
                  showlegend=False,
                  text=[f"₹{w_opt:,.0f}/wk"],
                  textposition=pos,
                  textfont=dict(size=11, color=color),
                  cliponaxis=False,
                  marker=dict(
                      size=11, color=color, line=dict(width=2, color="white")
                  ),
              )
          )
        fig.update_layout(
            title=dict(
                text="AeroBuds Pro ANC Weekly Diminishing Returns Curves",
                x=0.0,
                y=0.97,
                font=dict(size=15, color="#0f172a"),
            ),
            xaxis_title="Weekly Channel Spend (INR ₹)",
            yaxis_title="Weekly Incremental Revenue (INR ₹)",
            height=460,
            margin=dict(l=20, r=35, t=65, b=95),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                font=dict(size=11),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

      with c_right:
        st.subheader(f"Weekly Pacing & Unit Sales Forecast ({weeks} Weeks)")
        weekly_rev = proposal["predicted_revenue"] / weeks
        weekly_units = int(round(weekly_rev / UNIT_PRICE_INR))
        pacing_rows = []
        for w in range(1, weeks + 1):
          pacing_rows.append({
              "Week": f"Week {w}",
              "Meta (₹)": f"₹{alloc['meta_spend']/weeks:,.0f}",
              "Google (₹)": f"₹{alloc['google_spend']/weeks:,.0f}",
              "Inf. (₹)": f"₹{alloc['influencer_spend']/weeks:,.0f}",
              "Paid Lift": f"₹{weekly_rev:,.0f} ({weekly_units} units)",
          })
        st.dataframe(
            pd.DataFrame(pacing_rows),
            use_container_width=True,
            hide_index=True,
            height=220,
        )

        if len(history) > 1:
          st.caption(
              "Multi-Pass Comparison: Unconstrained Raw Peak vs. Policy-Governed"
              " Safe Plan"
          )
          raw_roas = history[0]["projected_roas"]
          gov_roas = history[-1]["projected_roas"]
          roas_delta = round(gov_roas - raw_roas, 2)
          pct_cost = round(abs(roas_delta) / max(raw_roas, 1e-6) * 100, 1)

          comp_df = pd.DataFrame([
              {
                  "Pass": (
                      f"Pass {h['iteration']}"
                      f" ({'Unconstrained' if h['iteration']==1 else 'Governed'})"
                  ),
                  "Status": (
                      "REJECTED (Risk Breach)"
                      if h["iteration"] < len(history)
                      else "APPROVED (Safe)"
                  ),
                  "Meta": f"₹{h['allocation']['meta_spend']:,.0f}",
                  "Google": f"₹{h['allocation']['google_spend']:,.0f}",
                  "Influencer": f"₹{h['allocation']['influencer_spend']:,.0f}",
                  "Paid ROAS": f"{h['projected_roas']}x",
              }
              for h in history
          ])
          st.dataframe(comp_df, use_container_width=True, hide_index=True)
          st.info(
              f"**Governance Risk-Return Trade-Off:** Pass 1 achieves a slightly"
              f" higher theoretical ROAS ({raw_roas}x) by over-concentrating"
              " AeroBuds spend on one platform. Pass 2 trades just"
              f" **{abs(roas_delta):.2f}x ({pct_cost}%)** of raw ROAS to"
              " eliminate single-channel dependency and defend brand search."
          )

      if ml_attr and ml_attr.get("causal_drivers"):
        st.divider()
        st.subheader(
            "Supervised ML Model Validation & Causal ROAS Attribution (Why This"
            " ROAS?)"
        )
        ml_c1, ml_c2, ml_c3, ml_c4 = st.columns(4)
        ml_c1.metric(
            "KKT Econometric ROAS",
            f"{proposal['projected_roas']}x",
            "Structural Solver",
        )
        ml_c2.metric(
            "Ridge ML Predicted ROAS",
            f"{ml_attr['ml_predicted_roas']}x",
            f"260 Variable Wks (R²={ml_attr['ml_r2_score']})",
        )
        elast = ml_attr.get("learned_elasticities", {})
        ml_c3.metric(
            "ML Learned Google Elasticity",
            f"α = {elast.get('google_alpha', 0.65)}",
            "Empirical Log-Log Fit",
        )
        ml_c4.metric(
            "ML Learned Adstock Effect",
            f"β = {elast.get('adstock_beta', 0.30)}",
            "Carryover Memory Weight",
        )

        st.markdown(f"🔍 {ml_attr['primary_cause_summary']}")

        attr_left, attr_right = st.columns([1.2, 1.0], gap="large")
        drivers_df = pd.DataFrame(ml_attr["causal_drivers"])
        with attr_left:
          st.dataframe(drivers_df, use_container_width=True, hide_index=True)

        with attr_right:
          roas_vals = [
              float(d["ROAS Contribution"].replace("+", "").replace("x", ""))
              for d in ml_attr["causal_drivers"]
          ]
          driver_names = [
              d["Causal Driver"].split("(")[0].strip()
              for d in ml_attr["causal_drivers"]
          ]
          max_x = max(roas_vals) * 1.28 if roas_vals else 3.0
          fig_attr = go.Figure(
              go.Bar(
                  x=roas_vals,
                  y=driver_names,
                  orientation="h",
                  text=[f"  +{v:.2f}x" for v in roas_vals],
                  textposition="outside",
                  cliponaxis=False,
                  marker_color=["#34A853", "#1877F2", "#E1306C", "#f59e0b"],
              )
          )
          fig_attr.update_layout(
              title=dict(
                  text="Causal Decomposition of Predicted Paid ROAS",
                  x=0.0,
                  y=0.96,
                  font=dict(size=14, color="#0f172a"),
              ),
              xaxis_title="ROAS Contribution (x)",
              xaxis=dict(range=[0, max_x]),
              height=300,
              margin=dict(l=15, r=50, t=55, b=30),
          )
          st.plotly_chart(fig_attr, use_container_width=True)
  else:
    st.info(
        "Click **Execute Pipeline** above to generate a timeline-scaled,"
        " policy-audited budget plan and ML causal ROAS attribution for"
        " AeroBuds Pro ANC."
    )

with tab_glassbox:
  st.subheader("Glass-Box Execution Timeline & Multi-Pass Governance Scorecards")
  st.plotly_chart(build_architecture_diagram(), use_container_width=True)

  if "last_result" in st.session_state:
    data = st.session_state["last_result"]

    audit_hist = data.get("audit_history", [])
    if audit_hist:
      st.markdown(
          "### Pass-by-Pass Policy Audit Scorecards (GovernanceAuditorAgent)"
      )
      for aud in audit_hist:
        p_num = aud.get("pass_num", 1)
        is_ok = aud.get("approved", False)
        status_label = (
            "APPROVED" if is_ok else "REJECTED (Triggering Re-Optimization)"
        )
        with st.expander(
            f"Pass {p_num} Governance Audit — Status: {status_label}",
            expanded=True,
        ):
          scorecard = aud.get("rule_scorecard", [])
          if scorecard:
            st.dataframe(
                pd.DataFrame(scorecard),
                use_container_width=True,
                hide_index=True,
            )
          if not is_ok and aud.get("updated_bounds"):
            st.warning(
                "**Enforced Solver Bounds Sent to QuantModelerAgent for Pass"
                f" {p_num + 1}:** `{aud.get('updated_bounds')}`"
            )

    st.markdown("### Chronological Execution Statements (Every Phase & Activity)")
    for idx, step in enumerate(data.get("trace_steps", []), 1):
      if isinstance(step, dict):
        status = step.get("status", "completed")
        phase_title = step.get("phase", f"Phase {idx}")
        actor = step.get("actor", "Multi-Agent System")
        mech = step.get("mechanism", "MCP / A2A Protocol")
        ts = step.get("timestamp", "")
        detail = step.get("detail", "")
        tech_io = step.get("technical_io", {})
      else:
        status = (
            "rejected"
            if "REJECTED" in step
            else ("approved" if "APPROVED" in step else "completed")
        )
        phase_title = f"Execution Step {idx}"
        actor = "OptiMix Agent Mesh"
        mech = "Protocol Execution"
        ts = ""
        detail = str(step)
        tech_io = {}

      box_class = (
          "phase-box-rejected"
          if status == "rejected"
          else ("phase-box-approved" if status == "approved" else "phase-box")
      )
      st.markdown(
          f"""
          <div class="{box_class}">
              <b>[{ts}] Step {idx}: {phase_title}</b><br>
              <small><b>Actor:</b> {actor}</small><br>
              <span class="mech-pill">Mechanism: {mech}</span><br>
              {detail}
          </div>
          """,
          unsafe_allow_html=True,
      )
      if tech_io:
        with st.expander(f"Inspect Step {idx} Inputs / Solver Outputs"):
          st.json(tech_io)
  else:
    st.caption(
        "Run a campaign scenario to inspect the full Glass-Box execution log"
        " and pass scorecards."
    )

with tab_data:
  st.subheader(
      "AeroBuds Pro ANC Quarterly Strategy & Variable Telemetry Playbook"
  )

  st.markdown(
      "### 1. How Agents Adapt AeroBuds Pro ANC Budgets Across Quarters (Q1–Q4)"
  )
  st.caption(
      "Consumer audio demand shifts sharply across the Indian retail calendar."
      " Adjust the quarterly budget below to see how **QuantModelerAgent**"
      " (KKT marginal math) and **GovernanceAuditorAgent** (brand safety"
      " guardrails) adapt channel splits and projected unit sales across Q1–Q4."
  )

  q_sim_budget = st.slider(
      "AeroBuds Pro ANC Quarterly Ad Budget (INR ₹ per 12-Week Quarter)",
      min_value=1200000,
      max_value=2400000,
      value=1200000,
      step=100000,
      format="₹%d",
  )

  quarter_regimes = [
      {
          "Quarter & Trend": "Q1 (Jan–Mar) • Commuter & Fitness Baseline",
          "Seasonality": 1.00,
          "Agent Decision & Guardrail Logic": (
              "Steady post-holiday demand (1.00x). Google captures ready-to-buy"
              " commuters searching 'best ANC earbuds under 3000'; Governance"
              " caps Tech Influencers at ₹1.5L to prevent off-peak overspend."
          ),
      },
      {
          "Quarter & Trend": "Q2 (Apr–Jun) • Summer Travel & College Ramp",
          "Seasonality": 1.05,
          "Agent Decision & Guardrail Logic": (
              "Mild travel & student lift (1.05x). Google Search and Meta"
              " Reels scale up to the 45% concentration cap to capture summer"
              " travel and college admission buyers."
          ),
      },
      {
          "Quarter & Trend": "Q3 (Jul–Sep) • Monsoon WFH & Pre-Festive Teaser",
          "Seasonality": 1.15,
          "Agent Decision & Guardrail Logic": (
              "Rising WFH & pre-sale demand (1.15x). Meta discovery ads build"
              " retargeting pools ahead of October sales while Governance"
              " keeps creator spend bounded below ₹1.5L."
          ),
      },
      {
          "Quarter & Trend": "Q4 (Oct–Dec) • Diwali Gifting & Unboxing Surge",
          "Seasonality": 1.35,
          "Agent Decision & Guardrail Logic": (
              "Peak festive gifting surge (1.35x > 1.20x threshold). Governance"
              " unlocks the Tech Influencer seasonal guardrail (up to 45% cap)"
              " so YouTube/Instagram unboxings drive viral Diwali gift volume."
          ),
      },
  ]

  q_rows = []
  for reg in quarter_regimes:
    sim = simulate_quarterly_governed_allocation(
        float(q_sim_budget), reg["Seasonality"]
    )
    q_rows.append({
        "Quarter & AeroBuds Buyer Trend": reg["Quarter & Trend"],
        "Demand Index": f"{reg['Seasonality']:.2f}x",
        "Meta Ads": (
            f"₹{sim['meta']:,.0f} ({sim['meta']/q_sim_budget*100:.1f}%)"
        ),
        "Google Search": (
            f"₹{sim['google']:,.0f} ({sim['google']/q_sim_budget*100:.1f}%)"
        ),
        "Tech Influencers": (
            f"₹{sim['influencer']:,.0f}"
            f" ({sim['influencer']/q_sim_budget*100:.1f}%)"
        ),
        "Paid Lift & Units": (
            f"₹{sim['paid_lift']:,.0f} (~{sim['est_units']:,} units)"
        ),
        "Paid ROAS": f"{sim['paid_roas']}x",
        "Multi-Agent Strategy Rationale": reg[
            "Agent Decision & Guardrail Logic"
        ],
        "_meta_raw": sim["meta"],
        "_google_raw": sim["google"],
        "_inf_raw": sim["influencer"],
        "_q_short": reg["Quarter & Trend"].split("•")[0].strip(),
    })

  q_df = pd.DataFrame(q_rows)
  st.dataframe(
      q_df.drop(
          columns=["_meta_raw", "_google_raw", "_inf_raw", "_q_short"]
      ),
      use_container_width=True,
      hide_index=True,
  )

  max_q_y = (
      max(
          q_df["_meta_raw"].max(),
          q_df["_google_raw"].max(),
          q_df["_inf_raw"].max(),
      )
      * 1.24
  )
  fig_q = go.Figure()
  fig_q.add_trace(
      go.Bar(
          x=q_df["_q_short"],
          y=q_df["_meta_raw"],
          name="Meta Ads (₹)",
          text=[f"₹{v/100000:.2f}L" for v in q_df["_meta_raw"]],
          textposition="outside",
          cliponaxis=False,
          marker_color="#1877F2",
      )
  )
  fig_q.add_trace(
      go.Bar(
          x=q_df["_q_short"],
          y=q_df["_google_raw"],
          name="Google Search (₹)",
          text=[f"₹{v/100000:.2f}L" for v in q_df["_google_raw"]],
          textposition="outside",
          cliponaxis=False,
          marker_color="#34A853",
      )
  )
  fig_q.add_trace(
      go.Bar(
          x=q_df["_q_short"],
          y=q_df["_inf_raw"],
          name="Tech Influencers (₹)",
          text=[f"₹{v/100000:.2f}L" for v in q_df["_inf_raw"]],
          textposition="outside",
          cliponaxis=False,
          marker_color="#E1306C",
      )
  )
  fig_q.update_layout(
      title=dict(
          text=(
              "AeroBuds Pro ANC Channel Shift Across Q1–Q4 (Budget:"
              f" ₹{q_sim_budget:,.0f}/Quarter)"
          ),
          x=0.0,
          y=0.97,
          font=dict(size=15, color="#0f172a"),
      ),
      xaxis_title="Fiscal Quarter & Consumer Audio Trend",
      yaxis_title="Allocated Spend (INR ₹)",
      yaxis=dict(range=[0, max_q_y]),
      barmode="group",
      bargap=0.22,
      bargroupgap=0.08,
      height=430,
      margin=dict(l=20, r=20, t=60, b=90),
      legend=dict(
          orientation="h",
          yanchor="top",
          y=-0.20,
          xanchor="center",
          x=0.5,
      ),
  )
  st.plotly_chart(fig_q, use_container_width=True)

  st.divider()

  st.markdown(
      "### 2. Realistic Variable Telemetry Engineering"
      " (`src/core/data_generator.py`)"
  )
  p_col1, p_col2, p_col3 = st.columns(3)
  with p_col1:
    st.info(
        "**Non-Uniform D2C Dynamics**\n"
        "- **Product SKU:** AeroBuds Pro ANC (`AERO-ANC-01` @ ₹2,999 MRP)\n"
        "- **Scale:** 260 Weeks (**5 Full Years: 2021–2025**) with **8% YoY"
        " brand growth**.\n"
        "- **Market Events:** Republic Day, Prime/Summer Sale, Freedom Sale,"
        " Diwali surges, plus **competitor flash-discount shocks**."
    )
  with p_col2:
    st.info(
        "**Adstock Carryover & Skewed Spend**\n"
        "- Rather than flat uniform numbers, Meta & Google follow right-skewed"
        " **Log-Normal** distributions and Influencers follow **Gamma**"
        " bursts.\n"
        "- **Geometric Adstock (θ = 0.30):** Prior weeks' video and creator"
        " ads carry residual awareness into subsequent weeks."
    )
  with p_col3:
    st.info(
        "**How Supervised ML Learns From It**\n"
        "- **Step 1 (DuckDB SQL):** `QuantModelerAgent` queries all 260"
        " variable weeks via MCP.\n"
        "- **Step 2 (KKT Solver):** Solves constrained marginal optimality.\n"
        "- **Step 3 (Ridge ML XAI):** Learns empirical elasticities from noisy"
        " data to validate ROAS and explain causal drivers."
    )

  try:
    hist_df = pd.read_csv("data/historical_campaigns.csv")
    with st.expander(
        f"Explore Full {len(hist_df)}-Week Variable AeroBuds Telemetry &"
        " Empirical Distributions",
        expanded=True,
    ):
      h1, h2, h3, h4 = st.columns(4)
      h1.metric("Total Observations", f"{len(hist_df)} Weeks (5 Yrs)")
      h2.metric(
          "Mean Weekly Revenue", f"₹{hist_df['total_revenue'].mean():,.0f}"
      )
      h3.metric(
          "Mean Weekly Unit Sales",
          f"{int(round(hist_df['total_revenue'].mean() / UNIT_PRICE_INR)):,}"
          " units/wk",
      )
      shock_count = int((hist_df["seasonality_index"] < 1.0).sum())
      h4.metric(
          "Competitor Shock Weeks",
          f"{shock_count} Weeks (0.87x dip)",
      )

      fig_hist = go.Figure()
      fig_hist.add_trace(
          go.Scatter(
              x=hist_df["week_date"],
              y=hist_df["total_revenue"],
              mode="lines",
              name="Weekly AeroBuds Revenue (₹)",
              line=dict(color="#0f172a", width=2.2),
          )
      )
      fig_hist.add_trace(
          go.Scatter(
              x=hist_df["week_date"],
              y=hist_df["meta_spend"]
              + hist_df["google_spend"]
              + hist_df["influencer_spend"],
              mode="lines",
              name="Total Weekly Ad Spend (₹)",
              line=dict(color="#2563eb", width=1.8, dash="dot"),
          )
      )
      fig_hist.update_layout(
          title=dict(
              text="5-Year Variable AeroBuds Telemetry (YoY Growth + Marketplace & Competitor Shocks)",
              x=0.0,
              y=0.96,
              font=dict(size=14, color="#0f172a"),
          ),
          xaxis_title="Campaign Week (2021–2025)",
          yaxis_title="INR (₹)",
          height=380,
          margin=dict(l=20, r=20, t=55, b=85),
          legend=dict(
              orientation="h",
              yanchor="top",
              y=-0.22,
              xanchor="center",
              x=0.5,
          ),
      )
      st.plotly_chart(fig_hist, use_container_width=True)

      fig_dist = go.Figure()
      fig_dist.add_trace(
          go.Histogram(
              x=hist_df["meta_spend"],
              name="Meta ~ LogNormal",
              opacity=0.65,
              marker_color="#1877F2",
              nbinsx=22,
          )
      )
      fig_dist.add_trace(
          go.Histogram(
              x=hist_df["google_spend"],
              name="Google ~ LogNormal",
              opacity=0.65,
              marker_color="#34A853",
              nbinsx=22,
          )
      )
      fig_dist.add_trace(
          go.Histogram(
              x=hist_df["influencer_spend"],
              name="Influencer ~ Gamma",
              opacity=0.65,
              marker_color="#E1306C",
              nbinsx=22,
          )
      )
      fig_dist.update_layout(
          title=dict(
              text="Non-Uniform Channel Spend Distributions (LogNormal & Gamma)",
              x=0.0,
              y=0.96,
              font=dict(size=14, color="#0f172a"),
          ),
          xaxis_title="Weekly Channel Spend (INR ₹)",
          yaxis_title="Frequency (Weeks)",
          barmode="overlay",
          height=380,
          margin=dict(l=20, r=20, t=55, b=85),
          legend=dict(
              orientation="h",
              yanchor="top",
              y=-0.22,
              xanchor="center",
              x=0.5,
          ),
      )
      st.plotly_chart(fig_dist, use_container_width=True)

      st.dataframe(hist_df.head(10), use_container_width=True, hide_index=True)
  except Exception as e:
    st.warning(f"Could not load local CSV preview: {e}")

  st.divider()

  st.markdown(
      "### 3. How Our AI Allocates Every Rupee for AeroBuds Pro ANC"
      " (Plain-English Guide)"
  )
  c1, c2 = st.columns(2, gap="large")

  with c1:
    st.markdown("""
        **Why Not Put 100% of the Budget in One Channel? (Diminishing Returns)**
        * **The Real-World Earbuds Problem:** Spending ₹50,000 on Google Search captures high-intent shoppers actively searching *"best ANC earbuds under ₹3,000"*. Dumping ₹5,00,000 into Google Search in a single week exhausts active searchers and drives up cost-per-click—dropping unit profitability.
        * **How OptiMix Solves It:** Our mathematical optimizer learns the **saturation point** of each channel for AeroBuds Pro ANC and balances spend across Meta, Google, and Tech Influencers so every rupee maximizes unit sales.
        """)
    channel_guide = pd.DataFrame([
        {
            "Channel": "Google Search",
            "Elasticity Score": "High (0.65)",
            "Role for AeroBuds Pro ANC (₹2,999)": (
                "Captures bottom-funnel buyers comparing ANC specs and prices"
                " right now."
            ),
        },
        {
            "Channel": "Meta Ads (IG/FB)",
            "Elasticity Score": "Medium-High (0.62)",
            "Role for AeroBuds Pro ANC (₹2,999)": (
                "Scales lifestyle video ads to daily commuters, gym-goers, and"
                " students with 30% Adstock carryover."
            ),
        },
        {
            "Channel": "Tech Influencers",
            "Elasticity Score": "Seasonal (0.58)",
            "Role for AeroBuds Pro ANC (₹2,999)": (
                "Saturates quickly in Q1–Q2; surges in Q4 Diwali via YouTube"
                " audio reviews & gift guides."
            ),
        },
    ])
    st.dataframe(channel_guide, use_container_width=True, hide_index=True)

    with st.expander(
        "View Underlying Econometric Formula (For Technical Reviewers)"
    ):
      st.latex(
          r"R_{\text{total}} = R_{\text{organic}}(t) + I_{\text{event}}(t) \cdot"
          r" \left(145 \cdot A_{\text{Meta}}^{0.62} + 135 \cdot"
          r" S_{\text{Google}}^{0.65} + 95 \cdot"
          r" A_{\text{Inf}}^{0.58}\right) + \epsilon_t, \quad \epsilon_t"
          r" \sim \mathcal{N}(0, \sigma_t^2)"
      )
      st.markdown(
          "- **`R_organic(t)`:** Growing organic weekly AeroBuds baseline"
          " (~₹1.40L–₹1.62L/week across 2021–2025).\n"
          "- **`A_Meta`, `A_Inf`:** Geometric Adstock carryover spend"
          " (`0.70 * S_t + 0.30 * S_{t-1}`).\n"
          "- **`I_event(t)`:** Market regime multiplier (`0.87x` competitor"
          " shock, `1.14x–1.22x` marketplace sales, `1.30x–1.44x` Diwali).\n"
          "- **`ε_t`:** Heteroscedastic market noise scaling with campaign"
          " volume."
      )

  with c2:
    st.markdown("""
        **Why Do We Need a Second AI Agent? (Brand & Risk Guardrails)**
        Pure math only cares about maximizing short-term clicks—it doesn't understand D2C brand protection. Our **Governance Auditor Agent** acts like a virtual VP of Marketing checking every AeroBuds budget against 5 business rules:
        1. **Platform Diversification (45% Cap):** Prevents over-relying on Meta or Google alone, protecting AeroBuds revenue against sudden CPM hikes or ad-account disruptions.
        2. **Brand Keyword Defense (₹50,000 Google Floor):** Ensures competitors never hijack *"AeroBuds Pro ANC"* search queries on Google.
        3. **Creator Overspend Control (₹1.5L Cap):** Caps tech influencer payouts during Q1–Q3 unless Q4 Diwali peak demand (`>1.2x`) justifies creator sponsorships.
        4. **Algorithm Learning Floor (₹25,000 Minimum):** Guarantees Meta and creator campaigns receive enough conversion volume to exit ad-delivery learning phases.
        5. **Weekly Viability Floor (POL-05: ₹1,00,000/Week):** Blocks out-of-distribution micro-weekly budgets to prevent artificially inflated ROAS extrapolations.
        """)

  if "last_result" in st.session_state and st.session_state["last_result"].get(
      "executed_sql"
  ):
    st.divider()
    st.caption(
        "Live SQL Telemetry Query Executed by QuantModelerAgent via MCP"
        " (`query_campaign_sql`):"
    )
    st.code(st.session_state["last_result"]["executed_sql"], language="sql")

with tab_telemetry:
  st.subheader("A2A JSON-RPC 2.0 Inter-Agent Message Logs")
  logs = st.session_state.get("a2a_logs", [])
  if logs:
    for idx, entry in enumerate(logs, 1):
      with st.expander(
          f"A2A Message #{idx} → Target: {entry['target']} | Method:"
          f" {entry['request']['method']}"
      ):
        col_req, col_res = st.columns(2)
        col_req.caption("Outbound JSON-RPC Payload")
        col_req.json(entry["request"])
        col_res.caption("Inbound Agent TaskResult")
        col_res.json(entry["response"])
  else:
    st.caption("Execute a pipeline run to capture live JSON-RPC payloads.")

with tab_copilot:
  st.subheader("OptiMix AI Technical Copilot (Codebase & Live-Run Q&A)")
  st.caption(
      "Ask anything about the architecture, MCP v2 tools, A2A JSON-RPC flow,"
      " KKT math, Adstock Ridge ML, POL-01 to POL-05 guardrails, or your last"
      " campaign run."
  )

  if "copilot_messages" not in st.session_state:
    st.session_state["copilot_messages"] = [{
        "role": "assistant",
        "content": (
            "Hi! I have indexed every function and policy in **OptiMix AI**."
            " Ask me how the KKT solver works, why `POL-05` blocks low weekly"
            " budgets, or how MCP v2 and A2A connect."
        ),
    }]

  with st.form("copilot_query_form", clear_on_submit=True):
    col_query, col_submit = st.columns([5, 1])
    with col_query:
      prompt = st.text_area(
          "Question",
          key="copilot_query",
          label_visibility="collapsed",
          placeholder="Ask a question...",
          height=68,
      )
    with col_submit:
      submitted = st.form_submit_button(
          "Send",
          type="primary",
          use_container_width=True,
      )

  # Clickable animated prompt buffer above the chatbox + cleanup of any old placeholder timer
  components.html(
      """
      <div id="optimix-try-asking-bar" title="Click to populate this question in the chatbox" style="
          display: flex;
          align-items: center;
          gap: 10px;
          background: linear-gradient(90deg, #f8fafc 0%, #eff6ff 100%);
          border: 1px solid #bfdbfe;
          border-left: 4px solid #2563eb;
          border-radius: 8px;
          padding: 10px 14px;
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          font-size: 0.88rem;
          color: #1e293b;
          box-shadow: 0 1px 2px rgba(0,0,0,0.04);
          cursor: pointer;
          user-select: none;
          transition: background 0.15s ease, border-color 0.15s ease;
      " onmouseover="this.style.borderColor='#2563eb'" onmouseout="this.style.borderColor='#bfdbfe'">
          <span style="
              background-color: #2563eb;
              color: #ffffff;
              font-size: 0.70rem;
              font-weight: 700;
              padding: 3px 8px;
              border-radius: 12px;
              white-space: nowrap;
              letter-spacing: 0.3px;
          ">TRY ASKING</span>
          <span id="optimix-buffer-text" style="color: #0f172a; font-weight: 500;"></span>
          <span style="
              display: inline-block;
              width: 2px;
              height: 15px;
              background-color: #2563eb;
              animation: blink 0.8s infinite;
          "></span>
      </div>
      <style>
          @keyframes blink {
              0%, 50% { opacity: 1; }
              51%, 100% { opacity: 0; }
          }
      </style>
      <script>
      (function() {
        const parentWin = window.parent;
        const parentDoc = parentWin.document;

        // 1. Kill any leftover placeholder animation timer and restore clean static placeholder
        if (parentWin.__optimixTypeTimer) {
          clearTimeout(parentWin.__optimixTypeTimer);
          parentWin.__optimixTypeTimer = null;
        }
        const chatBox = parentDoc.querySelector('textarea[aria-label="Question"]');
        if (chatBox) {
          chatBox.setAttribute("placeholder", "Ask a question...");
        }

        const prompts = [
          "How does the KKT Marginal-Utility Bisection Solver equalize channel returns?",
          "Why does POL-05 enforce a ₹1,00,000/week floor to stop power-law ROAS spikes?",
          "How does ml_explainer.py compute Adstock Ridge Regression in pure NumPy?",
          "Trace the A2A JSON-RPC 2.0 negotiation loop between Quant and Governance agents...",
          "How does MCP v2 decouple DuckDB SQL queries from the agent reasoning layer?",
          "How does 30% geometric Adstock carryover affect Meta and Influencer lift?"
        ];

        const barEl = document.getElementById("optimix-try-asking-bar");
        const targetEl = document.getElementById("optimix-buffer-text");
        let promptIdx = 0;
        let charIdx = 0;
        let isDeleting = false;

        // 2. On click, write the full active question directly into Streamlit's chat input
        barEl.addEventListener("click", function() {
          const inputEl = parentDoc.querySelector('textarea[aria-label="Question"]');
          if (!inputEl) return;

          const fullQuestion = prompts[promptIdx];
          const nativeSetter = Object.getOwnPropertyDescriptor(
            parentWin.HTMLTextAreaElement.prototype,
            "value"
          ).set;
          nativeSetter.call(inputEl, fullQuestion);
          inputEl.dispatchEvent(new Event("input", { bubbles: true }));
          inputEl.focus();
        });

        function tick() {
          const current = prompts[promptIdx];
          if (!isDeleting) {
            charIdx++;
            targetEl.textContent = current.slice(0, charIdx);
            if (charIdx === current.length) {
              isDeleting = true;
              setTimeout(tick, 1800);
              return;
            }
            setTimeout(tick, 38);
          } else {
            charIdx--;
            targetEl.textContent = current.slice(0, charIdx);
            if (charIdx === 0) {
              isDeleting = false;
              promptIdx = (promptIdx + 1) % prompts.length;
              setTimeout(tick, 350);
              return;
            }
            setTimeout(tick, 20);
          }
        }
        tick();
      })();
      </script>
      """,
      height=56,
  )

  if submitted and prompt.strip():
    st.session_state["copilot_messages"].append(
        {"role": "user", "content": prompt}
    )
    with st.spinner("Analyzing codebase & live session context..."):
      try:
        with httpx.Client(timeout=90.0) as client:
          resp = client.post(
              f"{A2A_BASE_URL}/copilot/ask",
              json={
                  "question": prompt,
                  "chat_history": st.session_state["copilot_messages"][:-1],
                  "live_context": st.session_state.get("last_result"),
              },
          )
          resp.raise_for_status()
          reply = resp.json().get("answer", "No response generated.")
      except Exception as e:
        reply = f"Copilot backend error: {e}"
    st.session_state["copilot_messages"].append(
        {"role": "assistant", "content": reply}
    )

  chat_container = st.container(height=500, border=True)
  with chat_container:
    for msg in st.session_state["copilot_messages"]:
      with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

  components.html(
      """
      <script>
      (function() {
        const parentDoc = window.parent.document;
        setTimeout(function() {
          const candidates = parentDoc.querySelectorAll(
            '[data-testid="stVerticalBlockBorderWrapper"]'
          );
          for (const element of candidates) {
            if (element.scrollHeight > element.clientHeight) {
              element.scrollTop = element.scrollHeight;
            }
          }
        }, 100);
      })();
      </script>
      """,
      height=0,
  )
