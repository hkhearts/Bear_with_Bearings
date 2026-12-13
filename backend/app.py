"""FastAPI application entry point for BEARING LAB simulator backend."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes.experiment_routes import REPLAY_MANAGER, router as experiment_router
from backend.routes.history_routes import router as history_router
from backend.routes.inference_routes import router as inference_router
from backend.routes.system_routes import router as system_router
from backend.services.lab_service import LAB_SERVICE
from backend.websocket.sim_ws import router as ws_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    LAB_SERVICE.initialize()
    yield
    await REPLAY_MANAGER.shutdown_all()


app = FastAPI(
    title="BEARING LAB — NASA IMS Predictive Maintenance Simulator API",
    version="1.0.0",
    lifespan=lifespan,
)

_extra_origins = [
    o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        *_extra_origins,
    ],
    allow_origin_regex=r"https://.*\.(vercel\.app|hf\.space|huggingface\.co|up\.railway\.app)$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system_router)
app.include_router(experiment_router)
app.include_router(inference_router)
app.include_router(history_router)
app.include_router(ws_router)


# Serve built React frontend if frontend/dist exists
_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
