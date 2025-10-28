from __future__ import annotations
import json
from typing import Any, Dict, List, Optional

from app.core import config
from app.services.embeddings import get_client, embed_query
from app.db.milvus import client as milvus_client
from app.models.notebook import FIELDS

# -------- 1) PLAN: user prompt -> {queries, filters} --------

_ALLOWED_FILTER_KEYS = [
    "min_available_quantity",   # int
    "min_ram_gb",               # int
    "min_ssd_gb",               # int
    "min_display_inch",         # float
    "max_display_inch",         # float
    "min_battery_life_hours",   # float
    "manufacturer_in",          # [str]
    "max_price_brutto",         # float
]

def plan_queries_and_filters(user_prompt: str) -> Dict[str, Any]:
    """Ask LLM for 1–3 short queries + a small safe filter json (STRICT JSON)."""
    sys_prompt = (
        "You are a shopping query planner for a laptop database (German or English). "
        "Return STRICT JSON with exactly two keys:\n"
        "  queries: array of 1–3 short semantic search strings (<=120 chars)\n"
        f"  filters: object using only these keys: {json.dumps(_ALLOWED_FILTER_KEYS)}\n"
        "Return JSON only. No prose."
    )

    client = get_client()
    resp = client.responses.create(
        model=config.RESPONSES_MODEL,
        input=[
            {"role": "system", "content": [{"type": "input_text", "text": sys_prompt}]},
            {"role": "user",   "content": [{"type": "input_text", "text": user_prompt}]},
        ],
        # If your SDK supports it: response_format={"type":"json_object"}
    )
    raw = (resp.output_text or "").strip()
    try:
        data = json.loads(raw)
        qs = data.get("queries") if isinstance(data.get("queries"), list) else []
        qs = [str(q).strip()[:120] for q in qs[:3] if str(q).strip()]
        if not qs:
            qs = [user_prompt.strip()[:120]]
        flt = data.get("filters") if isinstance(data.get("filters"), dict) else {}
        flt = {k: flt[k] for k in _ALLOWED_FILTER_KEYS if k in flt}
        return {"queries": qs, "filters": flt}
    except Exception:
        return {"queries": [user_prompt.strip()[:120]], "filters": {}}

# -------- 2) FILTER: compile to Milvus boolean expr --------

def compile_milvus_filter(f: Dict[str, Any]) -> Optional[str]:
    """Compile safe boolean expression using your current collection fields."""
    parts: List[str] = []

    def add(expr: Optional[str]):
        if expr and expr.strip():
            parts.append(expr.strip())

    # Scalars
    if isinstance(f.get("min_available_quantity"), (int, float)):
        add(f"available_quantity >= {int(f['min_available_quantity'])}")
    if isinstance(f.get("min_ram_gb"), (int, float)):
        add(f"ram_gb >= {int(f['min_ram_gb'])}")
    if isinstance(f.get("min_ssd_gb"), (int, float)):
        add(f"ssd_gb >= {int(f['min_ssd_gb'])}")
    if isinstance(f.get("min_display_inch"), (int, float)):
        add(f"display_inch >= {float(f['min_display_inch']):.2f}")
    if isinstance(f.get("max_display_inch"), (int, float)):
        add(f"display_inch <= {float(f['max_display_inch']):.2f}")
    if isinstance(f.get("min_battery_life_hours"), (int, float)):
        add(f"battery_life_hours >= {float(f['min_battery_life_hours']):.2f}")
    if isinstance(f.get("max_price_brutto"), (int, float)):
        add(f"price_brutto >= 0 and price_brutto <= {float(f['max_price_brutto']):.2f}")

    # manufacturer IN [...]
    mans = f.get("manufacturer_in")
    if isinstance(mans, list) and mans:
        safe_vals = [m for m in mans if isinstance(m, str) and m.strip()]
        if safe_vals:
            quoted = ",".join([f'"{m.replace("\"","")}"' for m in safe_vals])
            add(f"manufacturer in [{quoted}]")

    return " and ".join(parts) if parts else None

# -------- 3) RETRIEVE: run Milvus vector search --------

def milvus_search(queries: List[str], k: int, filter_expr: Optional[str]) -> Dict[str, List[Dict[str, Any]]]:
    cli = milvus_client()
    results: Dict[str, List[Dict[str, Any]]] = {}

    for q in queries:
        vec = embed_query(q)
        kwargs = dict(
            collection_name=config.COLLECTION,
            data=[vec],
            limit=k,
            output_fields=FIELDS,
            search_params={"metric_type": config.SEARCH_METRIC},
        )
        if filter_expr:
            kwargs["filter"] = filter_expr
        out = cli.search(**kwargs)
        hits = out[0] if out else []
        rows = [{f: h.get(f) for f in FIELDS} for h in (hits or [])]
        results[q] = rows
    return results

# -------- 4) ADVISE: friendly message --------

def _summarize_for_llm(res: Dict[str, List[Dict[str, Any]]], max_items: int = 8) -> str:
    lines: List[str] = []
    for q, items in res.items():
        lines.append(f"Query: {q}")
        if not items:
            lines.append("  - (no matches)")
            continue
        for i, it in enumerate(items[:max_items], 1):
            name = it.get("name") or "(no name)"
            mfr = it.get("manufacturer")
            price = it.get("price_brutto")
            ram = it.get("ram_gb"); ssd = it.get("ssd_gb"); sz = it.get("display_inch")
            cpu = it.get("cpu")
            addl = []
            if mfr: addl.append(mfr)
            if isinstance(ram,(int,float)) and ram>0: addl.append(f"{int(ram)}GB RAM")
            if isinstance(ssd,(int,float)) and ssd>0: addl.append(f"{int(ssd)}GB SSD")
            if isinstance(sz,(int,float)) and sz>0: addl.append(f'{sz}"')
            if cpu: addl.append(str(cpu))
            spec = ", ".join(addl)
            price_str = f" (€{price:.2f})" if isinstance(price,(int,float)) else ""
            lines.append(f"  {i}. {name}{price_str}{(' — '+spec) if spec else ''}")
    return "\n".join(lines)

def advisor_reply(user_prompt: str, retrieved: Dict[str, List[Dict[str, Any]]]) -> str:
    client = get_client()
    sys_prompt = (
        "You are a witty, friendly laptop advisor. "
        "Write 2–4 sentences (German if the user is German). "
        "Be concrete about why the top picks fit."
        "Be funny and make it fun to read."
    )
    content = (
        f"User request:\n{user_prompt}\n\n"
        "Candidate products:\n"
        f"{_summarize_for_llm(retrieved)}\n\n"
        "Recommend 1–3 options and explain why they fit."
    )
    resp = client.responses.create(
        model=config.RESPONSES_MODEL,
        input=[
            {"role": "system", "content": [{"type": "input_text", "text": sys_prompt}]},
            {"role": "user",   "content": [{"type": "input_text", "text": content}]},
        ],
    )
    return (resp.output_text or "").strip()