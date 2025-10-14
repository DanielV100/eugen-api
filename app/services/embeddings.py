# app/services/embeddings.py
from __future__ import annotations
from typing import List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
from app.core import config

_client_instance: OpenAI | None = None

def get_client() -> OpenAI:
    """Return a singleton OpenAI client."""
    global _client_instance
    if _client_instance is None:
        if not config.OPENAI_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client_instance = OpenAI(api_key=config.OPENAI_KEY)
    return _client_instance

def embedding_dim() -> int:
    """Return the expected embedding dimension for the configured model."""
    if config.OPENAI_MODEL == "text-embedding-3-small":
        return 1536
    if config.OPENAI_MODEL == "text-embedding-3-large":
        return 3072
    return 1536 

def embed_documents(texts: List[str]) -> List[List[float]]:
    client = get_client()
    resp = client.embeddings.create(model=config.OPENAI_MODEL, input=texts)
    return [d.embedding for d in resp.data]

def embed_query(q: str) -> List[float]:
    """Shortcut for embedding a single query string."""
    return embed_documents([q])[0]