import os
from fastapi import APIRouter, HTTPException
from pymilvus import MilvusClient

router = APIRouter()

def getenv_int(key: str, default: int) -> int:
    v = os.getenv(key)
    try:
        return int(v) if v and v.strip() else default
    except Exception:
        return default

COLLECTION = os.getenv("NOTEBOOKS_COLLECTION", "notebooks")
MILVUS_URI = os.getenv("MILVUS_URI")                  
MILVUS_DB_PATH = os.getenv("MILVUS_DB_PATH", "milvus.db")
BATCH_SIZE = getenv_int("NOTEBOOKS_BATCH_SIZE", 1000)

FIELDS = [
    "id", "name", "manufacturer", "display_inch", "cpu",
    "ram_gb", "ssd_gb", "battery_life_hours",
    "price_brutto", "available_quantity", "image_path", "description", "item_type",
]

_client: MilvusClient | None = None
def milvus() -> MilvusClient:
    global _client
    if _client is None:
        _client = MilvusClient(uri=MILVUS_URI) if MILVUS_URI else MilvusClient(MILVUS_DB_PATH)
    return _client

@router.get("/get-all-notebooks", tags=["notebooks"])
def get_all_notebooks():
    try:
        client = milvus()
        stats = client.get_collection_stats(COLLECTION) or {}
        try:
            total = int(stats.get("row_count") or 0)
        except Exception:
            total = 0

        if total <= 0:
            return []

        results = []
        offset = 0
        while offset < total:
            chunk = client.query(
                collection_name=COLLECTION,
                filter="",  
                output_fields=FIELDS,
                limit=min(BATCH_SIZE, total - offset),
                offset=offset,
            ) or []
            results.extend(chunk)
            if not chunk:
                break
            offset += len(chunk)

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch notebooks: {e}")