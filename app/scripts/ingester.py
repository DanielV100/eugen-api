#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
from app.services.embeddings import embed_documents, embedding_dim

from pymilvus import DataType, MilvusClient

# --------------------------- Logging ---------------------------

def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

log = logging.getLogger("ingest")

# ---------------------- Parsing helpers -----------------------

DECIMAL_COMMA = re.compile(r"(\d+),(\d+)")
NUM_INCH = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:\"|inch|zoll)', re.IGNORECASE)
NUM_CM = re.compile(r'(\d+(?:[.,]\d+)?)\s*cm', re.IGNORECASE)
NUM_GB = re.compile(r'(\d+(?:[.,]\d+)?)\s*gb', re.IGNORECASE)
NUM_HOURS = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:h|std|stunden|hours?)', re.IGNORECASE)

def parse_decimal(s: str) -> float:
    if not s:
        return 0.0
    s = DECIMAL_COMMA.sub(r"\1.\2", s.strip())
    try:
        return float(s)
    except Exception:
        return 0.0

def extract_first_number(pattern: re.Pattern, text: str) -> float:
    if not text:
        return 0.0
    m = pattern.search(text)
    return parse_decimal(m.group(1)) if m else 0.0

def parse_display_inch(val: str) -> float:
    if not val:
        return 0.0
    inch = extract_first_number(NUM_INCH, val)
    if inch:
        return inch
    cm = extract_first_number(NUM_CM, val)
    return round(cm / 2.54, 2) if cm else 0.0

def parse_ram_gb(val: str) -> int:
    return int(round(extract_first_number(NUM_GB, val))) if val else 0

def parse_ssd_gb(val: str) -> int:
    if not val:
        return 0
    m_gb = NUM_GB.search(val)
    if m_gb:
        return int(round(parse_decimal(m_gb.group(1))))
    m_tb = re.search(r'(\d+(?:[.,]\d+)?)\s*tb', val, re.IGNORECASE)
    return int(round(parse_decimal(m_tb.group(1)) * 1024)) if m_tb else 0

def parse_battery_hours(val: str) -> float:
    return extract_first_number(NUM_HOURS, val) if val else 0.0

def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return default if cur is None else cur

def normalize_top_features(tf: Dict[str, Any]) -> Dict[str, str]:
    if not isinstance(tf, dict):
        return {}
    kv = {str(k).strip().lower(): str(v).strip() for k, v in tf.items()}
    norm: Dict[str, str] = {}
    for k in ["displaygröße", "displaygroesse", "display size", "display", "größe display"]:
        if k in kv:
            norm["display_size_raw"] = kv[k]; break
    for k in ["prozessormodell", "cpu", "prozessor", "processor"]:
        if k in kv:
            norm["cpu_raw"] = kv[k]; break
    for k in ["arbeitsspeicher", "ram"]:
        if k in kv:
            norm["ram_raw"] = kv[k]; break
    for k in ["ssd", "speicher", "storage"]:
        if k in kv:
            norm["ssd_raw"] = kv[k]; break
    for k in ["akkulaufzeit (bis zu)", "akkulaufzeit", "batterie", "battery life"]:
        if k in kv:
            norm["battery_raw"] = kv[k]; break
    return norm

def parse_top_feature_fields(spv: Dict[str, Any]) -> Tuple[float, str, int, int, float]:
    tf = spv.get("top_features") or {}
    tfn = normalize_top_features(tf)
    return (
        parse_display_inch(tfn.get("display_size_raw", "")),
        (tfn.get("cpu_raw", "") or "")[:128],
        parse_ram_gb(tfn.get("ram_raw", "")),
        parse_ssd_gb(tfn.get("ssd_raw", "")),
        parse_battery_hours(tfn.get("battery_raw", "")),
    )

def build_semantic_text(spv: Dict[str, Any]) -> str:
    pieces = [str(spv.get("name") or ""), str(spv.get("description") or "")]
    tf = spv.get("top_features") or {}
    if isinstance(tf, dict):
        pieces.append(" | ".join(f"{k}: {v}" for k, v in tf.items()))
    manu = safe_get(spv, ["manufacturer", "manufacturer_name"], "")
    if manu:
        pieces.append(f"Manufacturer: {manu}")
    item_type = spv.get("item_type") or ""
    if item_type:
        pieces.append(f"Type: {item_type}")
    cat = safe_get(spv, ["tracking_info", "categories"], "")
    if cat:
        pieces.append(f"Categories: {cat}")
    edition = safe_get(spv, ["product_edition", "value"], "")
    if edition:
        pieces.append(f"Edition: {edition}")
    return " | ".join([p for p in pieces if p])

def load_singleproductviews(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))

    def extract(container: Dict[str, Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for it in container.get("list_items") or []:
            spv = it.get("SingleProductView")
            if isinstance(spv, dict):
                out.append(spv)
        return out

    rows: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        rows.extend(extract(data))
    elif isinstance(data, list):
        for obj in data:
            if isinstance(obj, dict):
                rows.extend(extract(obj))
    # deduplicate by id
    dedup: Dict[str, Dict[str, Any]] = {}
    for spv in rows:
        pid = str(spv.get("id") or "")
        if pid:
            dedup[pid] = spv
    return list(dedup.values())

# ---------------------- Embedding (offline) -------------------

class LocalHashEmbedding:
    """Deterministic 768-dim unit vector from text (offline)."""
    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _vec(self, s: str) -> List[float]:
        v = [0.0] * self.dim
        for token in (s or "").split():
            h = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(0, min(len(h), self.dim * 4), 4):
                idx = (i // 4) % self.dim
                val = int.from_bytes(h[i:i+4], "little", signed=False)
                v[idx] += (val % 2001 - 1000) / 1000.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def encode_documents(self, docs: List[str]) -> List[List[float]]:
        return [self._vec(d) for d in docs]

    def encode_queries(self, qs: List[str]) -> List[List[float]]:
        return [self._vec(q) for q in qs]

def get_embedder(dim: int = 768) -> LocalHashEmbedding:
    # Keep it offline & deterministic for a showcase project
    return LocalHashEmbedding(dim=dim)

# ----------------------- Milvus helpers -----------------------

# ----------------------- Milvus helpers -----------------------

def ensure_collection(client: MilvusClient, name: str, dim: int, drop: bool, metric: str = "COSINE") -> None:
    if drop and client.has_collection(name):
        log.info("Dropping existing collection '%s'…", name)
        client.drop_collection(name)

    if client.has_collection(name):
        log.info("Collection '%s' already exists — keeping schema.", name)
        return

    log.info("Creating collection '%s' (dim=%d)…", name, dim)
    schema = client.create_schema(auto_id=False, description="EUGEN notebooks demo")

    # primary + core attrs
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("name", DataType.VARCHAR, max_length=512)
    schema.add_field("manufacturer", DataType.VARCHAR, max_length=128)
    schema.add_field("display_inch", DataType.DOUBLE)
    schema.add_field("cpu", DataType.VARCHAR, max_length=128)
    schema.add_field("ram_gb", DataType.INT64)
    schema.add_field("ssd_gb", DataType.INT64)
    schema.add_field("battery_life_hours", DataType.DOUBLE)

    schema.add_field("price_brutto", DataType.DOUBLE)
    schema.add_field("available_quantity", DataType.INT64)
    schema.add_field("image_path", DataType.VARCHAR, max_length=512)
    schema.add_field("description", DataType.VARCHAR, max_length=2048)
    schema.add_field("item_type", DataType.VARCHAR, max_length=64)

    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type=metric)

    client.create_collection(collection_name=name, schema=schema, index_params=index_params)
    log.info("Collection '%s' created.", name)


def to_row(spv: Dict[str, Any], emb: List[float]) -> Dict[str, Any]:
    display_inch, cpu, ram_gb, ssd_gb, battery_h = parse_top_feature_fields(spv)
    price = spv.get("price") or {}
    avail = spv.get("availability_view") or {}

    return {
        "id": str(spv.get("id") or ""),
        "name": (spv.get("name") or "")[:512],
        "manufacturer": (safe_get(spv, ["manufacturer", "manufacturer_name"], "") or "")[:128],
        "display_inch": float(display_inch),
        "cpu": (cpu or "")[:128],
        "ram_gb": int(ram_gb),
        "ssd_gb": int(ssd_gb),
        "battery_life_hours": float(battery_h),
        "price_brutto": float(price.get("brutto") or 0.0),
        "available_quantity": int(avail.get("available_quantity") or 0),
        "image_path": (spv.get("image_path") or "")[:512],
        "description": (spv.get("description") or "")[:2048],
        "item_type": (spv.get("item_type") or "")[:64],

        "embedding": emb,
    }

def chunked(xs: List[Any], n: int) -> Iterable[List[Any]]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]

# --------------------------- Main -----------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ingest notebooks JSON into Milvus (Lite by default).")
    ap.add_argument("--json", default="data/notebooks.json", help="Path to source JSON")
    ap.add_argument("--collection", default="notebooks", help="Milvus collection name")
    ap.add_argument("--db", default="milvus.db", help="Milvus Lite DB filename (ignored if --uri is set)")
    ap.add_argument("--uri", default=None, help="Remote Milvus/Zilliz URI (e.g., http://host:19530)")
    ap.add_argument("--batch", type=int, default=256, help="Batch size for insert")
    ap.add_argument("--drop", action="store_true", help="Drop existing collection first")
    ap.add_argument("--metric", default="COSINE", choices=["COSINE", "L2", "IP"], help="Vector metric")
    ap.add_argument("-v", "--verbose", action="count", default=1, help="Increase log verbosity (-v, -vv)")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    src = Path(args.json)
    if not src.exists():
        raise FileNotFoundError(f"JSON not found: {src}")

    log.info("Loading data from %s …", src)
    spvs = load_singleproductviews(src)
    if not spvs:
        log.warning("No products found. Nothing to ingest.")
        return
    log.info("Found %d unique products.", len(spvs))

    # Connect (Lite by default = single file, very convenient for a repo)
    client = MilvusClient(uri=args.uri) if args.uri else MilvusClient(args.db)
    log.info("Milvus target: %s", f"remote {args.uri}" if args.uri else f"Lite DB '{args.db}'")

    # Schema / index
    dim = embedding_dim()
    ensure_collection(client, args.collection, dim=dim, drop=args.drop, metric=args.metric)

    # Embed + insert
    embedder = get_embedder(dim=dim)
    total = len(spvs)
    inserted = 0

    for batch in chunked(spvs, args.batch):
        texts = [build_semantic_text(spv) for spv in batch]
        embs = embed_documents(texts)

        rows: List[Dict[str, Any]] = []
        for spv, emb in zip(batch, embs):
            rid = str(spv.get("id") or "")
            if not rid:
                continue
            rows.append(to_row(spv, emb))

        if not rows:
            continue

        client.insert(collection_name=args.collection, data=rows)
        inserted += len(rows)
        log.info("Inserted %d/%d", inserted, total)

    # Make sure the collection is ready for search
    try:
        client.load_collection(args.collection)
    except Exception as e:
        log.debug("load_collection note: %s", e)

    stats = client.get_collection_stats(args.collection)
    row_count = stats.get("row_count") if isinstance(stats, dict) else "?"
    log.info("Done. Collection '%s' row_count=%s", args.collection, row_count)

if __name__ == "__main__":
    main()