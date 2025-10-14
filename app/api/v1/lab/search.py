
from __future__ import annotations
from dotenv import load_dotenv


load_dotenv()
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from app.core import config
from app.models.notebook import FIELDS, NotebookOut
from app.services.embeddings import embed_query
from app.db.milvus import client as milvus_client

router = APIRouter()

@router.get("/search", response_model=List[NotebookOut], tags=["notebooks"])
def search_notebooks(q: str = Query(..., min_length=2), k: int = Query(config.SEARCH_TOP_K, ge=1, le=100)):
    """
    Vector search over notebooks. Returns top-K hits with fields.
    """
    try:
        vec = embed_query(q)
        cli = milvus_client()
        res = cli.search(
            collection_name=config.COLLECTION,
            data=[vec],
            limit=k,
            output_fields=FIELDS,
            search_params={"metric_type": config.SEARCH_METRIC},
        )
        hits: List[Dict[str, Any]] = res[0] if res else []
        # You can add a friendlier score if you want; here we just return fields (clean).
        return [{f: h.get(f) for f in FIELDS} for h in hits]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")