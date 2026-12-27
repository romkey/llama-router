"""Workers dashboard users register for themselves.

A user may connect their own llama-router to this hub as a worker. Its
providers and models are then theirs alone: only requests made with the API
keys they issued, and their dashboard chats, can use them, and nobody else
sees them. (Administrators see the worker itself, to manage it.)

The owner can offer a worker to everyone. It stays private until an
administrator approves, on the Workers tab. Administrators are emailed about
new workers and offers (see ``worker_notices``).

A worker is named ``<username>/<name>``, so users cannot take each other's
names, nor learn of them by trying.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from .. import audit
from ..config import settings
from ..database import Database
from ..models import (
    SHARING_APPROVED,
    SHARING_DECLINED,
    SHARING_PRIVATE,
    SHARING_REQUESTED,
)
from . import deps, management_keys
from .pages import _is_admin, _person_id, dash_page_ctx, templates
from .routes.workers import (
    delete_worker,
    issue_worker,
    parse_worker_name,
    rotate_worker,
    worker_rows,
)

router = APIRouter()

# The ``workers.name`` column.
MAX_FULL_NAME = 64


def _owner_id(request: Request) -> int:
    owner = _person_id(request)
    if owner is None:
        raise HTTPException(status_code=403, detail="Sign in to register a worker")
    return owner


async def _own_worker(db: Database, owner: int, worker_id: int) -> dict[str, Any]:
    worker = await db.get_worker(worker_id)
    if worker is None or worker["owner_user_id"] != owner:
        raise HTTPException(status_code=404, detail="Worker not found")
    return worker


def _expires_at(body: dict[str, Any]) -> int | None:
    return management_keys.expiry_from_days(body.get("expires_in_days"))


def _shared(body: dict[str, Any], *, required: bool = False) -> bool:
    value = body.get("shared")
    if value is None and not required:
        return False
    if not isinstance(value, bool):
        raise HTTPException(status_code=400, detail="shared must be true or false")
    return value


def _offered(request: Request) -> str:
    """What an offer to share becomes: an administrator's needs no approval."""
    return SHARING_APPROVED if _is_admin(request) else SHARING_REQUESTED


@router.get("/my-workers", response_class=HTMLResponse)
async def my_workers_page(request: Request) -> Response:
    return templates.TemplateResponse(
        request,
        "my_workers.html",
        await dash_page_ctx(
            request,
            {
                "max_workers": settings.max_workers_per_user,
                "worker_hub_enabled": settings.worker_hub_enabled,
            },
        ),
    )


@router.get("/api/my-workers")
async def list_my_workers(request: Request) -> JSONResponse:
    owner = _owner_id(request)
    return JSONResponse(
        {
            "workers": await worker_rows(
                deps.get_db(), deps.get_pm(), owner_user_id=owner
            ),
            "limits": {"max_workers": settings.max_workers_per_user},
        }
    )


@router.post("/api/my-workers")
async def create_my_worker(request: Request) -> JSONResponse:
    """Body: {name, expires_in_days?, shared?}. The answer has the token,
    which is not shown again."""
    owner = _owner_id(request)
    body = await deps.json_body(request)
    db = deps.get_db()
    name = f"{request.state.dashboard_user.username}/{parse_worker_name(body)}"
    if len(name) > MAX_FULL_NAME:
        raise HTTPException(
            status_code=400,
            detail=f"{name} is longer than {MAX_FULL_NAME} characters; "
            "choose a shorter name",
        )
    sharing = _offered(request) if _shared(body) else SHARING_PRIVATE
    expires_at = _expires_at(body)
    limit = settings.max_workers_per_user
    if limit > 0 and len(await db.list_workers(owner)) >= limit:
        raise HTTPException(
            status_code=409,
            detail=f"You already have {limit} workers; remove one to add another",
        )
    created = await issue_worker(
        request,
        name,
        expires_at,
        owner_user_id=owner,
        sharing=sharing,
        notify_admins=not _is_admin(request),
    )
    await audit.record(
        request,
        "my_worker.create",
        ("worker", created["id"]),
        audit.changes(None, {"name": name, "sharing": sharing}),
    )
    return JSONResponse({**created, "sharing": sharing}, status_code=201)


@router.post("/api/my-workers/{worker_id:int}/rotate")
async def rotate_my_worker(worker_id: int, request: Request) -> JSONResponse:
    """Body: {expires_in_days?}. A new token; the old one stops working."""
    owner = _owner_id(request)
    body = await deps.json_body(request)
    worker = await _own_worker(deps.get_db(), owner, worker_id)
    return JSONResponse(await rotate_worker(request, worker, _expires_at(body)))


@router.post("/api/my-workers/{worker_id:int}/sharing")
async def share_my_worker(worker_id: int, request: Request) -> JSONResponse:
    """Body: {shared}. Offer the worker to everyone, or take that back: it is
    private at once, and offering it again needs approval again."""
    owner = _owner_id(request)
    shared = _shared(await deps.json_body(request), required=True)
    db = deps.get_db()
    worker = await _own_worker(db, owner, worker_id)
    if shared:
        sharing = _offered(request)
        expected: tuple[str, ...] = (SHARING_PRIVATE, SHARING_DECLINED)
        if sharing == SHARING_APPROVED:
            expected += (SHARING_REQUESTED,)
    else:
        sharing = SHARING_PRIVATE
        expected = (SHARING_REQUESTED, SHARING_APPROVED, SHARING_DECLINED)
    changed = await deps.get_pm().set_worker_sharing(
        worker,
        sharing,
        expected=expected,
        # Taking an offer back keeps a registration not emailed about yet.
        notify_admins=None if not shared else sharing == SHARING_REQUESTED,
    )
    if not changed:
        # Already offered (or already private): nothing to do.
        worker = await _own_worker(db, owner, worker_id)
        return JSONResponse({"id": worker_id, "sharing": worker["sharing"]})
    await audit.record(
        request,
        "my_worker.sharing",
        ("worker", worker_id),
        audit.changes(worker, {"sharing": sharing}),
    )
    return JSONResponse({"id": worker_id, "sharing": sharing})


@router.delete("/api/my-workers/{worker_id:int}")
async def delete_my_worker(worker_id: int, request: Request) -> JSONResponse:
    owner = _owner_id(request)
    await delete_worker(await _own_worker(deps.get_db(), owner, worker_id))
    return JSONResponse({"deleted": worker_id})
