from __future__ import annotations
import os

def _env_str(name: str, default: str = "") -> str:
    v = (os.getenv(name) or "").strip()
    return default if v.lower() in {"", "none", "null", "nil"} else v

def _env_int(name: str, default: int) -> int:
    v = (os.getenv(name) or "").strip()
    try:
        return int(v) if v else default
    except Exception:
        return default

# App/API
APP_NAME       = _env_str("APP_NAME", "EUGEN API")
API_PREFIX     = _env_str("API_PREFIX", "/api/v1")

# Milvus
MILVUS_URI     = _env_str("MILVUS_URI", "")             
MILVUS_TOKEN   = _env_str("MILVUS_TOKEN", "")           
MILVUS_DB_PATH = _env_str("MILVUS_DB_PATH", "milvus.db")
COLLECTION     = _env_str("NOTEBOOKS_COLLECTION", "notebooks")

# Search / listing
SEARCH_TOP_K   = _env_int("SEARCH_TOP_K", 10)
SEARCH_METRIC  = _env_str("SEARCH_METRIC", "COSINE")    
LIST_BATCH     = _env_int("NOTEBOOKS_BATCH_SIZE", 1000)

# Embeddings (OpenAI)
EMBED_PROVIDER = _env_str("EMBEDDINGS_PROVIDER", "openai")
OPENAI_MODEL   = _env_str("OPENAI_EMBEDDINGS_MODEL", "text-embedding-3-small")
OPENAI_KEY     = _env_str("OPENAI_API_KEY", "")

# LLM 
RESPONSES_MODEL = _env_str("RESPONSES_MODEL", "gpt-5-nano")

# CORS (used by main.py)
CORS_ORIGINS   = [o.strip() for o in _env_str("CORS_ORIGINS", "*").split(",") if o.strip()]