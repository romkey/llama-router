"""Shared dependency accessors for dashboard routes."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, Request

from ..config import settings
from ..database import Database
from ..provider_manager import ProviderManager
from ..provider_secrets import session_signing_key
from ..worker_link.worker import WorkerLinkManager

if TYPE_CHECKING:
    from ..auto_benchmark import AutoBenchmarker
    from ..hf_archive.keeper import Keeper

_db: Database | None = None
_pm: ProviderManager | None = None
_worker_link: WorkerLinkManager | None = None
_auto_benchmark: AutoBenchmarker | None = None
_hf_archive: Keeper | None = None
_dashboard_session_secret_cache: str | None = None


def init(db: Database, pm: ProviderManager) -> None:
    global _db, _pm
    _db = db
    _pm = pm


def init_worker_link(manager: WorkerLinkManager) -> None:
    global _worker_link
    _worker_link = manager


def init_auto_benchmark(manager: AutoBenchmarker) -> None:
    global _auto_benchmark
    _auto_benchmark = manager


def init_hf_archive(keeper: Keeper | None) -> None:
    global _hf_archive
    _hf_archive = keeper


def hf_archive_if_running() -> Keeper | None:
    """The Hugging Face archive, or None when it is off."""
    return _hf_archive


def get_auto_benchmark() -> AutoBenchmarker:
    """The auto-benchmarker, creating an idle (not started) one for tests."""
    global _auto_benchmark
    from ..auto_benchmark import AutoBenchmarker

    db, pm = get_db(), get_pm()
    if _auto_benchmark is None or _auto_benchmark._db is not db:
        _auto_benchmark = AutoBenchmarker(db, pm)
    return _auto_benchmark


def auto_benchmark_if_running() -> AutoBenchmarker | None:
    """The auto-benchmarker the process started, or None (tests, not started)."""
    return _auto_benchmark


def get_worker_link() -> WorkerLinkManager:
    """Return the worker link manager, creating an idle one for tests."""
    global _worker_link
    db = get_db()
    if _worker_link is None or _worker_link.db is not db:
        _worker_link = WorkerLinkManager(db)
    return _worker_link


def get_db() -> Database:
    if _db is None:
        raise RuntimeError("db is not initialised; call init() first")
    return _db


def get_pm() -> ProviderManager:
    if _pm is None:
        raise RuntimeError("pm is not initialised; call init() first")
    return _pm


def invalidate_dashboard_session_secret_cache() -> None:
    global _dashboard_session_secret_cache
    _dashboard_session_secret_cache = None


async def get_dashboard_session_secret() -> str:
    global _dashboard_session_secret_cache
    if settings.session_secret.strip():
        return session_signing_key()
    if _dashboard_session_secret_cache:
        return _dashboard_session_secret_cache
    db = get_db()
    key = "dashboard_session_secret"
    val = await db.get_app_setting(key)
    if not val:
        # Another router on the same database may be generating one too:
        # both keep whichever was stored first, so cookies work on either.
        val = await db.add_app_setting(key, secrets.token_urlsafe(48))
    _dashboard_session_secret_cache = val
    return val


async def json_body(request: Request) -> dict[str, Any]:
    """The request body as a JSON object; 400 when it is not one.

    Usable as a FastAPI dependency or awaited directly, which keeps a
    route's own checks (admin, 404) ahead of body parsing.
    """
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="body must be JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    return body
