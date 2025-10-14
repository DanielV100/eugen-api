from __future__ import annotations
from typing import Optional
from pydantic import BaseModel

# The scalar fields stored in Milvus (keep in sync with ingestion schema)
FIELDS = [
    "id", "name", "manufacturer", "display_inch", "cpu",
    "ram_gb", "ssd_gb", "battery_life_hours",
    "price_brutto", "available_quantity", "image_path", "description", "item_type",
]

class NotebookOut(BaseModel):
    id: str
    name: Optional[str] = None
    manufacturer: Optional[str] = None
    display_inch: Optional[float] = None
    cpu: Optional[str] = None
    ram_gb: Optional[int] = None
    ssd_gb: Optional[int] = None
    battery_life_hours: Optional[float] = None
    price_brutto: Optional[float] = None
    available_quantity: Optional[int] = None
    image_path: Optional[str] = None
    description: Optional[str] = None
    item_type: Optional[str] = None