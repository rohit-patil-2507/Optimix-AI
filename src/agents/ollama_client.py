import logging
import os
from pathlib import Path
import socket
import httpx

ROOT_DIR = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def _load_env_file() -> None:
  """Loads .env key-value pairs directly without third-party dependencies."""
  env_path = ROOT_DIR / ".env"
  if not env_path.exists():
    return
  for raw_line in env_path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    k, v = line.split("=", 1)
    k = k.strip()
    v = v.strip().strip('"').strip("'")
    if k and not os.environ.get(k):
      os.environ[k] = v


_load_env_file()

_GROQ_AVAILABLE: bool | None = None

_GROQ_CLIENT = httpx.Client(
    base_url="https://api.groq.com/openai/v1",
    timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
)
_OLLAMA_CLIENT = httpx.Client(
    base_url="http://127.0.0.1:11434",
    timeout=httpx.Timeout(connect=0.5, read=60.0, write=0.5, pool=0.5),
)


def _can_resolve_groq() -> bool:
  """Fast DNS check (<5 ms) to verify api.groq.com is reachable before making HTTPS calls."""
  try:
    socket.getaddrinfo("api.groq.com", 443)
    return True
  except OSError:
    return False


def warm_llm_connection() -> str:
  """Pre-warms Groq TLS pool if online, or pre-warms local Ollama in RAM if offline."""
  global _GROQ_AVAILABLE
  _load_env_file()
  groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

  if groq_api_key and _can_resolve_groq():
    try:
      resp = _GROQ_CLIENT.get(
          "/models",
          headers={"Authorization": f"Bearer {groq_api_key}"},
      )
      if resp.status_code == 200:
        _GROQ_AVAILABLE = True
        return "Groq LPU TLS Pool Warmed (Online)"
      _GROQ_AVAILABLE = False
      return f"Groq HTTP {resp.status_code} — Switched to Local Ollama"
    except Exception:
      _GROQ_AVAILABLE = False

  _GROQ_AVAILABLE = False
  # Pre-warm local Ollama model in memory so fallback has zero cold-start lag
  try:
    _OLLAMA_CLIENT.post(
        "/api/generate",
        json={
            "model": "qwen2.5-coder:1.5b",
            "prompt": "OK",
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_predict": 1},
        },
    )
    return "Offline/DNS Restricted — Local Ollama (qwen2.5-coder:1.5b) Warmed in RAM"
  except Exception as ollama_err:
    return f"Groq DNS unreachable & Ollama offline ({ollama_err})"


def call_local_ollama(
    model: str,
    prompt: str,
    temperature: float = 0.5,
    max_tokens: int = 100,
    json_mode: bool = False,
) -> str:
  """Zero-overhead LLM router: uses Groq LPU when DNS/network is healthy,

  or routes immediately to pre-warmed local Ollama without retrying failed DNS.
  """
  global _GROQ_AVAILABLE
  _load_env_file()
  groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
  groq_model = os.getenv("GROQ_MODEL", "").strip() or "qwen/qwen3.8-27b"

  if _GROQ_AVAILABLE is None or not _GROQ_AVAILABLE:
    _GROQ_AVAILABLE = bool(groq_api_key) and _can_resolve_groq()

  if not groq_api_key:
    LOGGER.info("GROQ_API_KEY is not configured; using local Ollama.")
  elif not _GROQ_AVAILABLE:
    LOGGER.warning("Could not resolve api.groq.com; using local Ollama.")

  if groq_api_key and _GROQ_AVAILABLE:
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json",
    }
    payload: dict = {
        "model": groq_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Follow the task instructions and output format in the"
                    " user's prompt. Use the supplied context, reason carefully,"
                    " and provide a clear, complete, evidence-based answer."
                    " Do not invent details."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
      payload["response_format"] = {"type": "json_object"}

    try:
      resp = _GROQ_CLIENT.post(
          "/chat/completions", headers=headers, json=payload
      )
      resp.raise_for_status()
      answer = resp.json()["choices"][0]["message"]["content"].strip()
      if not answer:
        raise ValueError("Groq returned an empty completion.")
      LOGGER.info("Groq request succeeded with model %s.", groq_model)
      return answer
    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
      LOGGER.warning("Groq completion failed; using local Ollama: %s", exc)

  ollama_payload: dict = {
      "model": model,
      "prompt": prompt,
      "stream": False,
      "keep_alive": "30m",
      "options": {
          "temperature": temperature,
          "num_predict": max_tokens,
      },
  }
  if json_mode:
    ollama_payload["format"] = "json"

  resp = _OLLAMA_CLIENT.post("/api/generate", json=ollama_payload)
  resp.raise_for_status()
  return resp.json().get("response", "").strip()