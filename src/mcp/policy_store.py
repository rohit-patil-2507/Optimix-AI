# Phase 2: ChromaDB vector store ingestion for marketing policies
from pathlib import Path
import chromadb


def ingest_policies():
  policy_file = Path("docs/marketing_policies.md")
  if not policy_file.exists():
    raise FileNotFoundError(f"Policy file not found at {policy_file}")

  # Read rules (each numbered line becomes a distinct policy chunk)
  raw_text = policy_file.read_text(encoding="utf-8")
  policies = [
      line.strip()
      for line in raw_text.splitlines()
      if line.strip() and line.strip()[0].isdigit()
  ]

  # Initialize persistent local ChromaDB client
  client = chromadb.PersistentClient(path="chroma_db")

  # Reset collection if it already exists to prevent duplicates
  try:
    client.delete_collection(name="marketing_policies")
  except Exception:
    pass

  collection = client.create_collection(name="marketing_policies")

  # Add policy documents with unique IDs
  ids = [f"policy_{i+1}" for i in range(len(policies))]
  collection.add(documents=policies, ids=ids)

  print(
      f"Successfully ingested {len(policies)} policies into ChromaDB"
      " ('marketing_policies')."
  )


def query_policies(query_text: str, n_results: int = 4) -> list[str]:
  """Retrieves the most relevant compliance policies from ChromaDB."""
  client = chromadb.PersistentClient(path="chroma_db")
  collection = client.get_or_create_collection(name="marketing_policies")

  if collection.count() == 0:
    ingest_policies()

  results = collection.query(query_texts=[query_text], n_results=n_results)
  return results["documents"][0] if results["documents"] else []


if __name__ == "__main__":
  ingest_policies()
  print("\nTest Semantic Search for 'Meta Ads spend limit':")
  for rule in query_policies("Meta Ads spend limit", n_results=2):
    print(f" - {rule}")