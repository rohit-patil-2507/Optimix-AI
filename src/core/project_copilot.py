import ast
from pathlib import Path
import re
from src.agents.ollama_client import call_local_ollama

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

ARCHITECTURE_SUMMARY = """
OptiMix AI is a simulation-based glass-box multi-agent marketing mix and governance platform
for AeroBuds Pro ANC (SKU: AERO-ANC-01, MRP ₹2,999).
Core Architecture:
1. QuantModelerAgent (src/agents/quant_agent.py): Parses campaign directives (regex + Groq/Ollama fallback),
   queries 260 weeks of in-memory DuckDB telemetry via MCP v2, runs the KKT Marginal-Utility Bisection Solver,
   and negotiates bounds with GovernanceAuditorAgent over A2A JSON-RPC 2.0.
2. GovernanceAuditorAgent (src/agents/governance_agent.py): Audits proposals against 5 policies:
  - POL-01: 45% max channel concentration cap.
  - POL-02: ₹50,000 Google Search brand-defense floor.
  - POL-03: ₹1,50,000 Tech Influencer cap (unlocks to 45% when seasonality > 1.2x).
  - POL-04: ₹25,000 minimum learning-phase floor per active channel.
  - POL-05: ₹1,00,000/week minimum weekly viability floor to prevent power-law ROAS singularities.
3. Econometric & ML Engine:
  - KKT Solver (src/core/optimizer.py): Concave power-law diminishing returns (Google α=0.65, Meta α=0.62, Inf α=0.58).
  - ML Explainer (src/core/ml_explainer.py): Closed-form NumPy Log-Linear Adstock Ridge Regression trained on 260 weeks
    of variable telemetry (Log-Normal/Gamma spend, 30% Adstock carryover, marketplace spikes, 0.87x competitor shocks).
4. Protocols & Inference:
  - MCP v2 (src/mcp/server.py): Exposes query_campaign_sql, run_budget_optimizer, fetch_compliance_rules.
  - A2A Gateway (src/a2a/server.py): FastAPI JSON-RPC 2.0 server with /.well-known/agent.json discovery.
  - LLM Router (src/agents/ollama_client.py): Groq LPU with DNS-checked local Ollama fallback.
"""


class ProjectCopilot:
  """Full-project indexer + grounded Q&A copilot."""

  def __init__(self):
    self.code_chunks: list[dict] = []
    self.project_files: list[str] = []
    self._index_codebase()

  def _index_codebase(self) -> None:
    """Indexes project source, documentation, configuration, and agent cards."""
    for py_file in sorted(SRC_DIR.rglob("*.py")):
      rel_path = py_file.relative_to(ROOT_DIR).as_posix()
      self.project_files.append(rel_path)
      try:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source)
        lines = source.splitlines()
      except Exception:
        continue

      # Module-level chunks preserve imports, constants, routes, and setup code.
      for start in range(0, len(lines), 180):
        block = "\n".join(lines[start : start + 180])
        if block.strip():
          self.code_chunks.append({
              "file": rel_path,
              "symbol": f"module-lines-{start + 1}-{min(start + 180, len(lines))}",
              "text": f"[{rel_path} lines {start + 1}-{min(start + 180, len(lines))}]\n{block}",
          })

      for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
          try:
            segment = ast.get_source_segment(source, node) or ""
          except Exception:
            segment = ""
          doc = ast.get_docstring(node) or ""
          start_line = getattr(node, "lineno", "?")
          end_line = getattr(node, "end_lineno", start_line)
          self.code_chunks.append({
              "file": rel_path,
              "symbol": node.name,
              "text": (
                  f"[{rel_path} lines {start_line}-{end_line}] "
                  f"{node.__class__.__name__} {node.name}\n"
                  f"{doc}\n{segment}"
              ),
          })

    docs_dir = ROOT_DIR / "docs"
    if docs_dir.exists():
      for path in sorted(docs_dir.rglob("*")):
        if path.is_file():
          rel_path = path.relative_to(ROOT_DIR).as_posix()
          self.project_files.append(rel_path)
          try:
            text = path.read_text(encoding="utf-8")
          except Exception:
            continue
          lines = text.splitlines()
          for start in range(0, max(1, len(lines)), 120):
            block = "\n".join(lines[start : start + 120])
            if block.strip():
              self.code_chunks.append({
                  "file": rel_path,
                  "symbol": f"document-lines-{start + 1}-{min(start + 120, len(lines))}",
                  "text": f"[{rel_path} lines {start + 1}-{min(start + 120, len(lines))}]\n{block}",
              })

    for path in (ROOT_DIR / "README.md", ROOT_DIR / "requirements.txt"):
      if not path.exists():
        continue
      rel_path = path.relative_to(ROOT_DIR).as_posix()
      self.project_files.append(rel_path)
      text = path.read_text(encoding="utf-8")
      lines = text.splitlines()
      for start in range(0, max(1, len(lines)), 100):
        block = "\n".join(lines[start : start + 100])
        if block.strip():
          self.code_chunks.append({
              "file": rel_path,
              "symbol": f"document-lines-{start + 1}-{min(start + 100, len(lines))}",
              "text": f"[{rel_path} lines {start + 1}-{min(start + 100, len(lines))}]\n{block}",
          })

  def _retrieve_relevant_code(
      self, question: str, top_k: int = 3, max_chars: int = 4000
  ) -> str:
    q_lower = question.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", q_lower))
    stopwords = {
        "about", "after", "also", "answer", "are", "ask", "can", "could",
        "does", "each", "from", "give", "how", "into", "is", "please",
        "project", "tell", "that", "the", "this", "what", "when", "where",
        "which", "why", "with", "would", "your",
    }
    content_tokens = {t for t in tokens if len(t) > 2 and t not in stopwords}
    hindi_aliases = {
        "kkt": ("kkt", "यूटिलिटी", "न्यूनतम"),
        "budget": ("budget", "बजट", "खर्च"),
        "policy": ("policy", "नीति", "नियम"),
        "guardrail": ("guardrail", "सुरक्षा", "नियम"),
        "mcp": ("mcp", "एमसीपी"),
        "a2a": ("a2a", "ए2ए"),
        "adstock": ("adstock", "एडस्टॉक"),
        "sql": ("sql", "डेटाबेस"),
        "optimizer": ("optimizer", "अनुकूलन", "सॉल्वर"),
    }
    for english_term, aliases in hindi_aliases.items():
      if any(alias in q_lower for alias in aliases):
        content_tokens.add(english_term)

    scored = []
    for chunk in self.code_chunks:
      haystack = f"{chunk['file']} {chunk['symbol']} {chunk['text']}".lower()
      score = 0
      for token in content_tokens:
        score += haystack.count(token) * 2
        if f"/{token}" in haystack or f"_{token}" in haystack:
          score += 2
      if chunk["file"] in q_lower:
        score += 20
      if score > 0:
        scored.append((score, chunk["text"]))
    scored.sort(key=lambda x: x[0], reverse=True)

    if not scored:
      return (
          "No highly specific section matched. Use the complete architecture "
          "summary, file inventory, and live session state. If the question "
          "cannot be grounded in these sources, say that explicitly."
      )

    sections = [item[1] for item in scored[:top_k]]
    context = "\n\n---\n\n".join(sections)
    if len(context) > max_chars:
      context = context[:max_chars] + "\n[Additional indexed project context omitted]"
    return context

  def answer_query(
      self,
      question: str,
      chat_history: list[dict] | None = None,
      live_context: dict | None = None,
      language: str | None = None,
  ) -> str:
    code_context = self._retrieve_relevant_code(
        question, top_k=3, max_chars=4000
    )
    contains_devanagari = any("\u0900" <= char <= "\u097f" for char in question)
    asks_for_hindi = bool(
        re.search(
            r"\b(in\s+)?(hindi|hind[iī]|हिन्दी|हिंदी)\b",
            question,
            flags=re.IGNORECASE,
        )
    )
    response_language = (
        "Hindi"
        if (language == "hi" or contains_devanagari or asks_for_hindi)
        else "English"
    )

    live_summary = "No pipeline run executed in this session yet."
    if live_context:
      prop = live_context.get("proposal") or {}
      audit = live_context.get("audit") or {}
      live_summary = (
          f"Last Run -> Budget: ₹{prop.get('total_budget', 'N/A')}, "
          f"Weeks: {live_context.get('duration_weeks', 'N/A')}, "
          f"ROAS: {prop.get('projected_roas', 'N/A')}x, "
          f"Approved: {audit.get('approved', False)}, "
          f"Summary: {audit.get('final_summary', 'N/A')}"
      )

    recent_turns = ""
    if chat_history:
      for msg in chat_history[-2:]:
        content = str(msg.get("content", ""))[:300]
        recent_turns += f"{msg['role'].upper()}: {content}\n"

    prompt = (
        "You are the OptiMix AI Technical Copilot. Answer the user's question"
        " concisely and accurately using ONLY the project architecture, indexed"
        " source code, documentation, configuration, agent cards, and live"
        " session state below. Cite exact file names,"
        " function names, or policy IDs (POL-01 to POL-05) when relevant."
        f" Respond in {response_language}. Use the user's language naturally;"
        " keep technical identifiers and policy IDs unchanged."
        " Explain the answer for a non-technical business user:"
        " use short sentences, plain language, familiar marketing examples,"
        " and no unexplained jargon or equations."
        " When a term is necessary, explain it in one simple line."
        " Prefer 3 short sections or bullets only when they improve clarity."
        " If the question asks for a project mechanism, trace the request from"
        " Streamlit UI to A2A/MCP, the relevant agent or core module, policy or"
        " data layer, then back to the output."
        " Never invent APIs, formulas, files, behavior, or configuration."
        " If the evidence is insufficient, state what is and is not present"
        " in the indexed project.\n\n"
        f"=== ARCHITECTURE ===\n{ARCHITECTURE_SUMMARY}\n\n"
        "=== PROJECT FILE INVENTORY ===\n"
        f"{chr(10).join(sorted(set(self.project_files)))}\n\n"
        f"=== RELEVANT INDEXED PROJECT CONTEXT ===\n{code_context}\n\n"
        f"=== LIVE SESSION STATE ===\n{live_summary}\n\n"
        f"=== RECENT CHAT ===\n{recent_turns}\n"
        f"USER QUESTION: {question}\n"
        "ASSISTANT ANSWER:"
    )

    # Hard cap total prompt to ~7,500 chars (~1,900 tokens) to stay well under Groq's 413 limit
    if len(prompt) > 7500:
      prompt = prompt[:7500] + "\n\nUSER QUESTION: " + question + "\nASSISTANT ANSWER:"

    try:
      return call_local_ollama(
          model="qwen2.5-coder:1.5b",
          prompt=prompt,
          temperature=0.2,
          max_tokens=500,
      )
    except Exception as e:
      return (
          "⚠️ **Copilot LLM Inference Unavailable** — Showing direct indexed"
          " codebase context instead:\n\n"
          f"**Live Session State:** {live_summary}\n\n"
          f"**Relevant Project Context:**\n```text\n{code_context[:1500]}\n```\n"
          f"*(Diagnostic: `{type(e).__name__}: {e}`)*"
      )


_COPILOT_SINGLETON: ProjectCopilot | None = None


def get_project_copilot() -> ProjectCopilot:
  global _COPILOT_SINGLETON
  if _COPILOT_SINGLETON is None:
    _COPILOT_SINGLETON = ProjectCopilot()
  return _COPILOT_SINGLETON
