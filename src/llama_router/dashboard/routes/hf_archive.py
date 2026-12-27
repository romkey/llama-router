"""Archive page: what the Hugging Face archive holds and how it is doing."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ...config import settings
from ...hf_archive.keeper import BusyError, Keeper, NotArchivedError
from ...hf_archive.store import InvalidNameError, is_commit, validate_ref, validate_repo
from .. import deps
from ..pages import dash_page_ctx, templates

router = APIRouter()


def _keeper() -> Keeper:
    keeper = deps.hf_archive_if_running()
    if keeper is None:
        raise HTTPException(status_code=409, detail="The archive is off")
    return keeper


def _admin(request: Request) -> None:
    user = getattr(request.state, "dashboard_user", None)
    if user is None or not user.is_admin:
        raise HTTPException(status_code=403, detail="Forbidden")


async def _named(request: Request) -> tuple[dict[str, Any], str]:
    """The request body and the model it names."""
    body = await deps.json_body(request)
    repo = body.get("repo")
    try:
        if not isinstance(repo, str):
            raise InvalidNameError("repo is required")
        return body, validate_repo(repo.strip())
    except InvalidNameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _commit(body: dict[str, Any]) -> str | None:
    commit = body.get("commit")
    if commit is not None and not (isinstance(commit, str) and is_commit(commit)):
        raise HTTPException(status_code=400, detail="commit must be a full commit hash")
    return commit


def _ref(body: dict[str, Any], name: str) -> str:
    ref = body.get(name) or "main"
    try:
        if not isinstance(ref, str):
            raise InvalidNameError("invalid revision")
        return validate_ref(ref.strip())
    except InvalidNameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/archive", response_class=HTMLResponse)
async def archive_page(request: Request) -> Response:
    return templates.TemplateResponse(
        request,
        "archive.html",
        await dash_page_ctx(
            request,
            {
                "archive_on": deps.hf_archive_if_running() is not None,
                "archive_port": settings.hf_archive_port,
                "archive_local_only": settings.hf_archive_host
                in ("127.0.0.1", "localhost", "::1"),
            },
        ),
    )


@router.get("/api/archive")
async def api_archive() -> JSONResponse:
    """Every archived model with its versions, disk use and running jobs."""
    return JSONResponse(await _keeper().overview())


@router.post("/api/archive/models")
async def api_archive_model(request: Request) -> JSONResponse:
    """Archive every file of a version. Body: {repo, revision (default main)}."""
    _admin(request)
    keeper = _keeper()
    body, repo = await _named(request)
    keeper.archive_all(repo, _ref(body, "revision"))
    return JSONResponse({"ok": True}, status_code=202)


@router.post("/api/archive/check")
async def api_archive_check(request: Request) -> JSONResponse:
    """Check every model against Hugging Face and every file against its hash."""
    _admin(request)
    try:
        _keeper().start_check()
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse({"ok": True}, status_code=202)


@router.post("/api/archive/pin")
async def api_archive_pin(request: Request) -> JSONResponse:
    """Fix a branch to an archived commit, or (commit null) let it follow
    Hugging Face again. Body: {repo, ref (default main), commit}."""
    _admin(request)
    keeper = _keeper()
    body, repo = await _named(request)
    try:
        await keeper.pin(repo, _ref(body, "ref"), _commit(body))
    except NotArchivedError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"ok": True})


@router.post("/api/archive/delete")
async def api_archive_delete(request: Request) -> JSONResponse:
    """Delete a model, or one version of it. Body: {repo, commit (null: all)}."""
    _admin(request)
    keeper = _keeper()
    body, repo = await _named(request)
    if "commit" not in body:
        raise HTTPException(
            status_code=400, detail="commit is required; null deletes the whole model"
        )
    try:
        freed = await keeper.remove(repo, _commit(body))
    except NotArchivedError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (BusyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse({"freed_bytes": freed})
