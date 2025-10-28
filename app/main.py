from __future__ import annotations
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from app.core import config
from app.api.v1.lab import notebooks, search, advisor


app = FastAPI(title=config.APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS if config.CORS_ORIGINS != ["*"] else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(notebooks.router, prefix=config.API_PREFIX+"/lab", tags=["lab"])
app.include_router(search.router, prefix=config.API_PREFIX)
app.include_router(advisor.router, prefix=config.API_PREFIX)

@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "app": config.APP_NAME}