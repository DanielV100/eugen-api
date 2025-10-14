from __future__ import annotations
from typing import Optional, List, Dict, Any
from pymilvus import MilvusClient
from app.core import config

_client: Optional[MilvusClient] = None

def client() -> MilvusClient:
    """Singleton Milvus client. Uses remote when URI is set; otherwise Milvus Lite file DB."""
    global _client
    if _client is not None:
        return _client
    if config.MILVUS_URI:
        _client = MilvusClient(uri=config.MILVUS_URI, token=(config.MILVUS_TOKEN or None))
    else:
        _client = MilvusClient(config.MILVUS_DB_PATH)
    # sanity check
    _client.list_collections()
    return _client

def row_count(collection: str) -> int:
    stats = client().get_collection_stats(collection) or {}
    try:
        return int(stats.get("row_count") or 0)
    except Exception:
        return 0

def batched_query(collection: str, fields: List[str], batch: int) -> List[Dict[str, Any]]:
    total = row_count(collection)
    if total <= 0:
        return []
    results: List[Dict[str, Any]] = []
    offset = 0
    cli = client()
    while offset < total:
        chunk = cli.query(
            collection_name=collection,
            filter="",                       # empty expression must include limit
            output_fields=fields,
            limit=min(batch, total - offset),
            offset=offset,
        ) or []
        results.extend(chunk)
        if not chunk:
            break
        offset += len(chunk)
    return results