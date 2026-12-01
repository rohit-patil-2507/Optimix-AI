# 🧠 OptiMix AI: Glass-Box Multi-Agent Marketing Mix & Governance System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP v2](https://img.shields.io/badge/Protocol-MCP%20v2-0D9488)](https://modelcontextprotocol.io/)
[![A2A JSON-RPC 2.0](https://img.shields.io/badge/Protocol-A2A%20JSON--RPC%202.0-7C3AED)](https://github.com/google/A2A)
[![FastAPI](https://img.shields.io/badge/Gateway-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![DuckDB](https://img.shields.io/badge/Analytics-In--Memory%20DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **🔬 Simulation-Based Architectural Showcase:** All campaign spend, revenue, unit velocity, and ROAS figures in this repository are generated via a calibrated synthetic econometric simulation. This project is engineered specifically to demonstrate production-grade, interoperable integration between the **Model Context Protocol (MCP v2)**, the **Agent-to-Agent (A2A) JSON-RPC 2.0 protocol**, constrained non-linear optimization, and explainable machine learning.

---

## 🎯 Problem Statement

Modern D2C brands allocating multi-channel marketing budgets across **Meta Ads**, **Google Search**, and **Tech Influencers** face four compounding operational and technical challenges:

1. **Non-Linear Diminishing Returns & Ad Saturation:** Static spreadsheet splits and linear ROI heuristics fail to account for channel saturation. Doubling spend on a single high-converting channel (such as Google Search) rapidly exhausts active buyer intent, inflating customer acquisition costs and eroding marginal Return on Ad Spend (ROAS).
2. **Conflict Between Raw Mathematical ROI and Brand Governance:** Unconstrained mathematical optimizers chase short-term clicks by over-concentrating budgets into a single platform or starving brand-defense keywords. This exposes the business to platform CPM shocks, competitor keyword hijacking, and off-peak creator overspend—while rigid static rules leave substantial revenue on the table during peak seasonal surges (e.g., Diwali gifting).
3. **Black-Box Attribution & Lack of Auditability:** Traditional Marketing Mix Models (MMM) output opaque spend recommendations without explaining *why* a specific ROAS is projected (e.g., separating bottom-funnel search intent, multi-week Adstock carryover, and seasonal market tailwinds) or showing the exact cost of enforcing compliance guardrails.
4. **Tightly Coupled, Monolithic AI Pipelines:** Most multi-agent prototypes hardcode tool execution and inter-agent messaging inside a single script, preventing independent agent discovery, standardized tool access, and transparent protocol-level auditing.

---

## 💡 Solution Overview

**OptiMix AI** resolves these challenges by decoupling **quantitative budget optimization** from **enterprise risk governance** across two autonomous AI agents that communicate over standardized open protocols:

* **Standardized Tooling via MCP v2 (`MCPServer`):** Exposes an in-memory **DuckDB** analytical warehouse (260 weeks of telemetry), a **KKT Marginal-Utility Bisection Solver**, and an enterprise compliance policy store as decoupled, schema-validated MCP tools.
* **Multi-Agent Negotiation via A2A JSON-RPC 2.0:** `QuantModelerAgent` discovers `GovernanceAuditorAgent` via `.well-known/agent.json` Agent Cards and submits unconstrained budget proposals via `POST /governance/a2a` (`tasks/send`). If any brand-safety guardrail is breached, the auditor returns structured lower/upper solver bounds, triggering an automated constrained re-optimization pass.
* **Supervised Adstock Ridge ML & Causal ROAS XAI:** Independently trains a log-linear econometric Ridge regression model on 260 weeks of noisy sales telemetry to validate KKT ROAS projections and decompose causal lift drivers (channel elasticity, geometric Adstock carryover, and seasonal multipliers).
* **Sub-Second Glass-Box Execution:** Eliminates disk/OneDrive I/O bottlenecks via an in-memory DuckDB warehouse, pairs fast regex parsing with a hybrid **Groq LPU** (`qwen/qwen3.8-27b`) + DNS-checked local **Ollama** (`qwen2.5-coder:1.5b`) router, and visualizes every negotiation pass, policy scorecard, and raw JSON-RPC payload in real time.

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    User(["👤 D2C Brand Lead<br/>(Campaign Directive)"]) --> UI["🖥️ Streamlit Glass-Box UI<br/>(Interactive Pacing, Audits & XAI)"]
    UI -- "1. JSON-RPC tasks/send" --> Quant["🤖 QuantModelerAgent<br/>(FastAPI /quant/a2a)"]

    subgraph MCP["🛠️ Enterprise MCP Server v2 (In-Process Tools)"]
        DuckDB[("🗄️ In-Memory DuckDB<br/>260-Week Telemetry")]
        KKT["📐 KKT Bisection Solver<br/>(Constrained Diminishing Returns)"]
        PolicyStore["📜 Enterprise Policy Store<br/>(4 Brand-Safety Guardrails)"]
    end

    Quant -- "2. query_campaign_sql" --> DuckDB
    Quant -- "3. run_budget_optimizer" --> KKT
    Quant -- "4. A2A Audit Request (tasks/send)" --> Gov["🛡️ GovernanceAuditorAgent<br/>(FastAPI /governance/a2a)"]
    Gov -- "5. fetch_compliance_rules" --> PolicyStore

    Gov -- "6a. REJECTED: Return Enforced Bounds<br/>(Triggers Pass 2 Re-Optimization)" --> Quant
    Gov -- "6b. APPROVED: Executive Sign-Off<br/>(Groq LPU / Local Ollama)" --> RidgeML["📊 Supervised Adstock Ridge ML<br/>(Empirical ROAS & Causal Attribution)"]
    RidgeML --> UI
```

---

## 🎧 Flagship Case Study: AeroBuds Pro ANC (`SKU: AERO-ANC-01`)

To ground the multi-agent negotiation in realistic D2C unit economics, OptiMix AI models paid acquisition for **AeroBuds Pro ANC** (True Wireless Active Noise Cancellation Earbuds, **MRP ₹2,999**) across three channels:
1. **Google Search ($\alpha = 0.65$):** Captures high-intent, bottom-funnel shoppers comparing ANC earbuds under ₹3,000.
2. **Meta Ads — Instagram/Facebook ($\alpha = 0.62$):** Scales commuter, gym, and student lifestyle video ads with **30% geometric Adstock carryover** into subsequent weeks.
3. **Tech Influencers ($\alpha = 0.58$):** Saturates quickly during off-peak quarters (`Q1–Q3`) but drives high-converting unboxing surges during **Q4 Diwali** (`>1.20x` seasonality).

### Variable 260-Week Telemetry (`src/core/data_generator.py`)
Instead of uniform synthetic numbers, the generator produces **5 full years (260 weeks: 2021–2025)** of non-uniform D2C telemetry featuring:
* **Log-Normal & Gamma Spend Dispersion** scaled by **8% YoY brand growth**.
* **Geometric Adstock Carryover ($\theta = 0.30$):** Multi-week residual brand awareness from Meta and Influencer campaigns.
* **Exogenous Retail Shocks:** Republic Day (`1.14x`), Summer/Prime Sale (`1.18x`), Freedom Sale (`1.22x`), Diwali Gifting Peak (`1.30x–1.44x`), and stochastic **competitor flash-discount dips** (`0.87x`).
* **Heteroscedastic Market Noise:** Attribution variance scaling proportionally with campaign spend.


### 📐 Econometric Formulation & Low-Spend Boundary Guardrail

OptiMix AI models weekly paid incremental revenue ($\Delta R_{\text{weekly}}$) using a non-linear concave power-law diminishing-returns function with geometric Adstock carryover:

$$\Delta R_{\text{weekly}} = I_{\text{season}} \cdot \left(145 \cdot A_{\text{Meta}}^{0.62} + 135 \cdot S_{\text{Google}}^{0.65} + 95 \cdot A_{\text{Inf}}^{0.58}\right)$$

Where:
* **$S_i$** = Weekly channel spend (`Total Channel Budget / Campaign Weeks`).
* **$A_i$** = Geometric Adstock-adjusted spend ($0.70 \cdot S_t + 0.30 \cdot S_{t-1}$ for Meta; $0.65 \cdot S_t + 0.35 \cdot S_{t-1}$ for Influencers).
* **$I_{\text{season}}$** = Market regime multiplier (`1.00x` Q1 baseline up to `1.35x` Q4 Diwali peak).
* **$\alpha \in \{0.62, 0.65, 0.58\}$** = Diminishing-returns elasticity exponents ($\alpha < 1$).

#### Paid ROAS Derivation & Domain Validity Guardrail (`POL-05`)
Dividing total paid incremental revenue ($\Delta R_{\text{weekly}} \times W$) by total campaign spend ($B_{\text{total}} = B_{\text{weekly}} \times W$) yields:

$$\text{Projected Paid ROAS} = \frac{\Delta R_{\text{weekly}}}{B_{\text{weekly}}} \propto I_{\text{season}} \cdot B_{\text{weekly}}^{\alpha - 1}$$

* **Mathematical Edge Case:** Because $\alpha < 1$, the exponent $(\alpha - 1)$ is strictly negative. If a user stretches a micro-budget across too many weeks ($B_{\text{weekly}} \to 0$), the power-law curve approaches a mathematical singularity ($B_{\text{weekly}}^{\alpha - 1} \to \infty$), forecasting artificially inflated ROAS outside the historical training distribution.
* **Engineered Fix (`POL-05: Minimum Weekly Viability Floor`):** To preserve econometric validity and reflect real-world ad-auction learning thresholds, OptiMix AI enforces a hard minimum pacing floor of **₹1,00,000 per week** ($\frac{B_{\text{total}}}{W} \ge ₹1,00,000$). Any campaign directive below ₹1,00,000/week is flagged as non-viable rather than producing extrapolated ROAS forecasts.

### Enterprise Governance Guardrails (`GovernanceAuditorAgent`)
| Policy ID | Guardrail Rule | Enforcement Logic |
| :--- | :--- | :--- |
| **POL-01** | **45% Concentration Cap** | No single ad channel may exceed 45% of total campaign budget. |
| **POL-02** | **Brand Search Protection Floor** | Google Search must remain $\ge$ ₹50,000 total to block rival earbud keyword hijacking. |
| **POL-03** | **Influencer Seasonal Guardrail** | Tech Influencer spend is capped at ₹1,50,000 in `Q1–Q3`, unlocking up to 45% only during peak surges (`>1.20x`). |
| **POL-04** | **Algorithm Learning Floor** | Every active channel receives $\ge$ ₹25,000 to exit ad-platform delivery learning phases. |

---

## 📁 Project Structure

```text
optimix_ai/
├── docs/
│   └── agent_cards/
│       ├── quant_modeler_card.json       # A2A Discovery Card for QuantModelerAgent
│       └── governance_auditor_card.json  # A2A Discovery Card for GovernanceAuditorAgent
├── src/
│   ├── a2a/
│   │   ├── schemas.py                    # Pydantic JSON-RPC 2.0, TaskResult & Audit schemas
│   │   └── server.py                     # FastAPI A2A Gateway & TLS/MCP startup pre-warmer
│   ├── agents/
│   │   ├── quant_agent.py                # Quantitative planning, KKT loop & ML attribution
│   │   ├── governance_agent.py           # Deterministic policy audit & LLM executive sign-off
│   │   └── ollama_client.py              # Hybrid Groq LPU + DNS-checked Ollama router
│   ├── core/
│   │   ├── data_generator.py             # 260-week variable AeroBuds Pro ANC telemetry generator
│   │   ├── optimizer.py                  # KKT marginal-utility bisection solver
│   │   ├── ml_explainer.py               # Supervised Log-Linear Adstock Ridge ROAS explainer
│   │   └── project_copilot.py            # Project-wide indexed Q&A copilot
│   ├── mcp/
│   │   ├── server.py                     # MCP v2 server (In-memory DuckDB, KKT & Policy tools)
│   │   └── client_helper.py              # In-process MCP tool invocation wrapper
│   └── ui/
│       └── app.py                        # 5-tab Streamlit UI, campaign controls & Project Copilot
├── data/                                 # Auto-generated CSV & DuckDB artifacts
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart & Local Setup

### 1. Prerequisites
* **Python 3.11+**

### 2. Clone & Install Dependencies
```bash
https://github.com/rohit-patil-2507/Optimix-AI.git

cd optimix_ai

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure LLM Inference (Groq Cloud & Local Ollama)
OptiMix AI features a zero-overhead LLM router. It defaults to Groq for sub-second cloud inference and seamlessly falls back to a pre-warmed local Ollama model if your machine is offline or the API key is missing.

**Option A: Cloud Inference (Groq LPU — Recommended)**
1. Obtain a free API key from the [Groq Console](https://console.groq.com/).
2. Create a `.env` file in the project root and add your credentials:
   ```env
   GROQ_API_KEY=gsk_your_groq_api_key_here
   GROQ_MODEL=qwen/qwen3.8-27b
   ```

**Option B: Local Offline Inference (Ollama Fallback)**
If you skip the `.env` file or your network connection drops, the A2A gateway automatically routes tasks to Ollama via local port `11434`.
1. Download and install [Ollama](https://ollama.com/).
2. Pull the required lightweight local model by running this command in your terminal:
   ```bash
   ollama pull qwen2.5-coder:1.5b
   ```
*(Note: OptiMix AI automatically pre-warms this Ollama model in RAM during FastAPI startup to ensure local fallback inference executes deterministically in ~250ms without cold-start lag).*

### 4. Generate Telemetry & Launch Services
Open **two terminals** with your virtual environment activated:

**Terminal 1 — Start the A2A Protocol Gateway & MCP v2 Server (Port 8000):**
```bash
python -m src.core.data_generator
python -m src.a2a.server
```

**Terminal 2 — Launch the Streamlit Glass-Box Dashboard (Port 8501):**
```bash
streamlit run src/ui/app.py
```
Open **`http://localhost:8501`** in your browser, click **Discover Active A2A Agents** in the sidebar, and run any campaign preset.

---

## 📊 Dashboard Walkthrough

1. **Tab 1 — Executive Decision & Causal ROAS XAI:** Displays channel splits, weekly unit pacing (`AeroBuds Pro ANC @ ₹2,999`), diminishing-returns curves, Pass 1 vs. Pass 2 risk-return trade-offs, and the **Supervised Ridge ML Causal Attribution** breakdown.
2. **Tab 2 — Glass-Box Execution & Multi-Pass Audits:** Visualizes the live multi-agent topology alongside pass-by-pass policy scorecards and phase execution logs.
3. **Tab 3 — AeroBuds Quarterly & Data Playbook:** Interactive Q1–Q4 budget simulator showing how agents dynamically unlock Tech Influencer caps during Diwali surges (`>1.2x`), plus the 5-year variable telemetry explorer.
4. **Tab 4 — A2A Protocol Telemetry:** Inspects raw outbound JSON-RPC 2.0 `tasks/send` payloads and inbound `TaskResult` artifacts exchanged between agents.
5. **Tab 5 — Project Copilot Q&A:** Answers questions about project mechanisms and components using indexed Python source, documentation, agent cards, the README, dependency configuration, and the latest campaign run context. The input stays above a scrollable chat history; answers use plain language, default to English, and respond in Hindi when the user asks for Hindi or writes Hindi text.

### Campaign Prompt Validation

The **Execute Pipeline** control rejects incomplete or conversational prompts before contacting the A2A service or using a cached result. A prompt must describe a campaign or allocation task and include both a budget and campaign duration (weeks, months, quarter, sprint, or flash window). Invalid input displays **“Please write a proper allocation prompt.”** For example:

> Allocate ₹5,00,000 across Meta, Google and Influencer over 4 weeks.

This prevents general questions such as “How do you do?” from accidentally running a campaign with default budget and duration values. Preset campaign buttons remain available as ready-to-run examples.

### Project Copilot Q&A

The Q&A index is built from the project’s Python modules, `docs/`, `README.md`, and `requirements.txt`. It retrieves relevant code and documentation to explain how a feature works, including the path from the Streamlit interface through A2A/MCP, agents, policy checks, data, and core calculations. It includes the latest campaign result when available. Answers are instructed to be concise and understandable to non-technical users, preserve relevant component and policy names, and avoid inventing behavior that is not supported by the project sources. It is designed for questions about this repository; it cannot guarantee an answer to every possible question and should state when project evidence is insufficient.

The chat composer is positioned above a bounded, scrollable conversation panel. English is used by default; asking for Hindi or writing a question in Hindi requests a Hindi response. Suggested questions and default interface text remain in English.

---

## 🛠️ Tech Stack
* **Agent & Tool Protocols:** Model Context Protocol (`mcp >= 2.0`), Agent-to-Agent (`A2A` JSON-RPC 2.0), FastAPI, Uvicorn, Pydantic v2
* **Data, Optimization & ML:** DuckDB (In-Memory OLAP), NumPy, Pandas, Scikit-Learn (`Ridge`), KKT Marginal-Utility Bisection Solver
* **LLM Inference:** Groq Cloud LPU (`qwen/qwen3.8-27b`) with automatic DNS-checked local Ollama (`qwen2.5-coder:1.5b`) fallback
* **Visualization:** Streamlit, Plotly

---

## 👤 Author

**Rohit Patil**  
* **Location:** Ahmedabad, India  
* **Email:** [work.patilrohit@gmail.com](mailto:work.patilrohit@gmail.com)  
* **LinkedIn:** [linkedin.com/in/rohit-patil-646074361](https://www.linkedin.com/in/rohit-patil-646074361)