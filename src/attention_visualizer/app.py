"""FastAPI application factory for the Transformer Attention Visualizer."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from attention_visualizer.engine import (
    DEFAULT_MODEL_ID,
    AttentionEngine,
    DemoEngine,
    EngineUnavailableError,
    TransformersEngine,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CORS_ORIGINS = ("http://127.0.0.1:8000", "http://localhost:8000")


class AnalyzeRequest(BaseModel):
    """Request payload for ``POST /analyze``."""

    text: str = Field(..., min_length=1, max_length=4096)
    model_type: Literal["qwen", "custom"] = "qwen"
    layer_idx: int = Field(default=0, ge=0, le=256)


class BranchRequest(BaseModel):
    """Request payload for ``POST /branch``."""

    text: str = Field(..., min_length=1, max_length=4096)
    temperature: float = Field(default=1.0, ge=1e-3, le=5.0, allow_inf_nan=False)
    top_k: int = Field(default=50, ge=0, le=1000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0, allow_inf_nan=False)
    top_n: int = Field(default=5, ge=1, le=20)


def _resolve_default_engine() -> AttentionEngine:
    if os.getenv("ATTENTION_VISUALIZER_DEMO", "").lower() in {"1", "true", "yes"}:
        return DemoEngine()
    model_id = os.getenv("ATTENTION_VISUALIZER_MODEL", DEFAULT_MODEL_ID)
    trust_remote_code = os.getenv("ATTENTION_VISUALIZER_TRUST_REMOTE_CODE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    return TransformersEngine(model_id=model_id, trust_remote_code=trust_remote_code)


def _resolve_cors_origins(cors_origins: Sequence[str] | None) -> list[str]:
    if cors_origins is not None:
        return [origin.strip() for origin in cors_origins if origin.strip()]
    env_origins = os.getenv("ATTENTION_VISUALIZER_CORS_ORIGINS")
    if env_origins:
        return [origin.strip() for origin in env_origins.split(",") if origin.strip()]
    return list(DEFAULT_CORS_ORIGINS)


def create_app(
    engine: AttentionEngine | None = None,
    *,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_engine = engine if engine is not None else _resolve_default_engine()
    origins = _resolve_cors_origins(cors_origins)
    allow_credentials = "*" not in origins

    app = FastAPI(
        title="Attention Visualizer & Token Playground",
        version="0.2.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return active_engine.metadata().to_dict()

    @app.post("/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Empty text input")
        try:
            return active_engine.analyze(
                text=req.text,
                model_type=req.model_type,
                layer_idx=req.layer_idx,
            )
        except EngineUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Inference error in /analyze")
            raise HTTPException(status_code=500, detail="Inference error") from exc

    @app.post("/branch")
    def branch(req: BranchRequest) -> dict[str, Any]:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Empty text input")
        try:
            return active_engine.branch(
                text=req.text,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                top_n=req.top_n,
            )
        except EngineUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Inference error in /branch")
            raise HTTPException(status_code=500, detail="Inference error") from exc

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    else:
        logger.warning("Static asset directory not found: %s", STATIC_DIR)

    return app
