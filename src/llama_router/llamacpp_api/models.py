from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ..auth import from_hub, hub_provider, routing_preferences_from_request
from ..model_listing import listed_models, offline_models
from . import deps

router = APIRouter()


@router.get("/v1/models")
async def list_models(request: Request) -> JSONResponse:
    """Aggregate models from all online providers, plus model groups (OpenAI
    format). A hub sees only the providers shared with it."""
    prefs = await routing_preferences_from_request(deps.get_db(), request)
    models = await listed_models(
        deps.get_db(),
        deps.get_router(),
        hub_only=from_hub(request),
        provider_id=hub_provider(request),
        access=prefs.access if prefs else None,
        owner_user_id=prefs.owner_user_id if prefs else None,
    )
    content: dict[str, Any] = {
        "object": "list",
        "data": [
            {
                "id": m["name"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llama-router",
            }
            for m in models
        ],
    }
    if from_hub(request):
        # So the hub can tell a model that is down from one that is gone.
        down = await offline_models(
            deps.get_db(),
            deps.get_router(),
            {str(m["name"]) for m in models},
            provider_id=hub_provider(request),
            access=prefs.access if prefs else None,
        )
        content["offline_models"] = [{"id": m["name"]} for m in down]
    return JSONResponse(content=content)


@router.get("/v1/models/{model_name:path}")
async def get_model(model_name: str, request: Request) -> JSONResponse:
    """Return a single model or model group in OpenAI format."""
    prefs = await routing_preferences_from_request(deps.get_db(), request)
    models = await listed_models(
        deps.get_db(),
        deps.get_router(),
        hub_only=from_hub(request),
        provider_id=hub_provider(request),
        access=prefs.access if prefs else None,
        owner_user_id=prefs.owner_user_id if prefs else None,
    )
    for m in models:
        if m["name"] == model_name:
            return JSONResponse(
                content={
                    "id": m["name"],
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "llama-router",
                }
            )
    raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")


@router.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(content={"status": "ok"})
