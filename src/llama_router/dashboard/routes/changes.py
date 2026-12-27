"""Changes page: what came and went among the providers and their models, a
day or a week at a time, and how often each user is emailed about it."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ... import mailer
from ...catalog_changes import (
    DAILY,
    FREQUENCIES,
    OFF,
    VIEWS,
    headline,
    local_day,
    midnight,
    period_end,
    period_start,
    range_label,
    summarize,
)
from .. import deps
from ..pages import dash_page_ctx, templates

router = APIRouter()


async def _update(view: str, day: date | None) -> dict[str, Any]:
    """The update for the *view* period holding *day* (default: the latest
    with changes), and the starts of the nearest ones with changes."""
    db = deps.get_db()
    if day is None:
        latest = await db.last_catalog_change_before(datetime.max.replace(tzinfo=UTC))
        day = local_day(latest or datetime.now(UTC))
    try:
        start = period_start(view, day)
        end = period_end(view, start)
        since, until = midnight(start), midnight(end)
    except (OverflowError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="start is out of range") from exc
    older = await db.last_catalog_change_before(since)
    newer = await db.first_catalog_change_from(until)
    summary = summarize(await db.list_catalog_changes(since, until))
    return {
        "view": view,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "label": range_label(start, end),
        "headline": headline(summary),
        "in_progress": since <= datetime.now(UTC) < until,
        "providers": [
            {
                "name": p.name,
                "status": p.status,
                "previous_name": p.previous_name,
                "models_added": p.models_added,
                "models_removed": p.models_removed,
            }
            for p in summary
        ],
        "older": older and period_start(view, local_day(older)).isoformat(),
        "newer": newer and period_start(view, local_day(newer)).isoformat(),
    }


async def requested_update(request: Request) -> dict[str, Any]:
    q = request.query_params
    view = q.get("view")
    if not view:
        # The view matching the emails the user gets, if any.
        user = getattr(request.state, "dashboard_user", None)
        row = await deps.get_db().get_dashboard_user_by_id(user.id) if user else None
        chosen = row["digest_frequency"] if row else OFF
        view = chosen if chosen in VIEWS else DAILY
    if view not in VIEWS:
        raise HTTPException(status_code=400, detail=f"view must be one of {VIEWS}")
    raw = q.get("start")
    try:
        day = date.fromisoformat(raw) if raw else None
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="start must be a date (YYYY-MM-DD)"
        ) from exc
    return await _update(view, day)


Update = Annotated[dict[str, Any], Depends(requested_update)]


@router.get("/api/changes")
async def api_changes(update: Update) -> JSONResponse:
    """One update. Query: view (daily or weekly), start (any day in the
    period; default the latest with changes). ``older`` and ``newer`` are the
    ``start`` of the nearest updates either way, or null."""
    return JSONResponse(update)


@router.get("/changes", response_class=HTMLResponse)
async def changes_page(request: Request, update: Update) -> Response:
    return templates.TemplateResponse(
        request, "changes.html", await dash_page_ctx(request, {"update": update})
    )


@router.post("/account/digest")
async def account_digest(request: Request) -> JSONResponse:
    """Set the signed-in user's email digest.

    Body: {frequency: none, daily or weekly; email: address, or blank for the
    account's own}.
    """
    user = getattr(request.state, "dashboard_user", None)
    db = deps.get_db()
    row = await db.get_dashboard_user_by_id(user.id) if user else None
    if row is None:
        raise HTTPException(status_code=403, detail="Sign in to change your digest")
    body = await deps.json_body(request)
    frequency, email = body.get("frequency"), body.get("email") or ""
    if frequency not in FREQUENCIES:
        raise HTTPException(
            status_code=400, detail=f"frequency must be one of {FREQUENCIES}"
        )
    if not isinstance(email, str) or (
        email.strip() and not mailer.valid_address(email.strip())
    ):
        raise HTTPException(status_code=400, detail="That is not an email address")
    email = email.strip()
    if frequency != OFF and not (email or row["email"]):
        raise HTTPException(status_code=400, detail="Enter an email address")
    await db.set_digest_preferences(
        row["id"],
        frequency,
        # The account's own address is not copied, so a change to it at the
        # identity provider is followed.
        email if email and email != row["email"] else None,
        start=midnight(local_day(datetime.now(UTC))),
    )
    return JSONResponse({"status": "ok"})
