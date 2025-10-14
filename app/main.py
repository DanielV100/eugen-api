import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from app.api.v1.lab import notebooks

load_dotenv()  

#### APP CONFIG ####
APP_NAME = os.getenv("APP_NAME")
API_PREFIX = os.getenv("API_PREFIX")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS").split(",") if o.strip()]

app = FastAPI(title=APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#### LAB ROUTES ####
app.include_router(notebooks.router, prefix=API_PREFIX+"/lab", tags=["lab"])