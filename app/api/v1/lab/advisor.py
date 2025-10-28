from __future__ import annotations
from typing import Dict, List, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.eugen import (
    plan_queries_and_filters,
    compile_milvus_filter,
    milvus_search,
    advisor_reply,
)

router = APIRouter()

class AdvisorRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2000)
    k: int = Field(6, ge=1, le=20)

class AdvisorResponse(BaseModel):
    plan: Dict[str, Any]
    filter_expr: Optional[str]
    results: Dict[str, List[Dict[str, Any]]]
    message: str

@router.post("/advisor", response_model=AdvisorResponse, tags=["advisor"])
def advisor(req: AdvisorRequest):
    try:
        plan = plan_queries_and_filters(req.prompt)
        filt = compile_milvus_filter(plan.get("filters", {}))
        results = milvus_search(plan["queries"], req.k, filt)
        message = advisor_reply(req.prompt, results)
        print(f"Message: {message}")
        return AdvisorResponse(plan=plan, filter_expr=filt, results=results, message=message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"EUGEN loop failed: {e}")