from __future__ import annotations
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException
from app.core import config
from app.models.notebook import FIELDS, NotebookOut
from app.db.milvus import batched_query

router = APIRouter()

@router.get("/get-all-notebooks", response_model=List[NotebookOut], tags=["notebooks"])
def get_all_notebooks():
    """
    Minimal showcase endpoint: return all notebooks (batched to satisfy Milvus' limit requirement).
    """
    try:
        return batched_query(config.COLLECTION, FIELDS, config.LIST_BATCH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch notebooks: {e}")