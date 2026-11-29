import httpx
import numpy as np

from .data import normalize

# must be the same model and query prefix jobradar uses, or resume and job vectors aren't comparable
DEFAULT_URL = "http://127.0.0.1:11434/v1"
MODEL = "nomic-embed-text"
QUERY_PREFIX = "search_query: "


def embed_queries(texts: list[str], base_url: str = DEFAULT_URL, model: str = MODEL,
                  api_key: str = "ollama") -> np.ndarray:
    resp = httpx.post(f"{base_url}/embeddings", timeout=120,
                      headers={"Authorization": f"Bearer {api_key}"},
                      json={"model": model, "input": [QUERY_PREFIX + t[:4000] for t in texts]})
    resp.raise_for_status()
    data = sorted(resp.json()["data"], key=lambda d: d["index"])
    return normalize(np.array([d["embedding"] for d in data], dtype=np.float32))
