from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..auth import from_hub, hub_provider, routing_preferences_from_request
from ..model_listing import key_allows, listed_models
from . import deps

router = APIRouter()


@router.get("/api/tags")
async def list_tags(request: Request) -> JSONResponse:
    """Aggregate models from all online providers, plus model groups (a hub
    sees only the providers shared with it)."""
    prefs = await routing_preferences_from_request(deps.get_db(), request)
    models = await listed_models(
        deps.get_db(),
        deps.get_router(),
        hub_only=from_hub(request),
        provider_id=hub_provider(request),
        access=prefs.access if prefs else None,
        owner_user_id=prefs.owner_user_id if prefs else None,
    )
    return JSONResponse(content={"models": models})


@router.get("/api/version")
async def version(request: Request) -> JSONResponse:
    from .. import __version__

    await routing_preferences_from_request(deps.get_db(), request)
    return JSONResponse(content={"version": __version__})


@router.get("/api/ps")
async def ps(request: Request) -> JSONResponse:
    """Show which models are being served across providers (a hub sees only
    the providers shared with it)."""
    prefs = await routing_preferences_from_request(deps.get_db(), request)
    access = prefs.access if prefs else None
    pm = deps.get_pm()
    infos = await pm.list_provider_infos()
    hub = from_hub(request)
    only = hub_provider(request)
    owner = prefs.owner_user_id if prefs and not hub else None
    running = []
    for info in infos:
        if hub and not pm.shares_with_hub(info.provider):
            continue
        if only is not None and info.provider.id != only:
            continue
        if not info.provider.visible_to(owner):
            continue
        if info.active_requests > 0:
            for m in info.models:
                if not await key_allows(deps.get_router(), access, m.name):
                    continue
                running.append(
                    {
                        "name": m.name,
                        "size": m.size,
                        "digest": m.digest,
                        "details": m.details or {},
                    }
                )
    return JSONResponse(content={"models": running})
