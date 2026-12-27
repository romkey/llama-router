"""The dashboard's pages and APIs, one router per tab."""

from __future__ import annotations

from fastapi import APIRouter

from . import (
    api_keys,
    audit,
    benchmarks,
    changes,
    health,
    hf_archive,
    home,
    login,
    model_aliases,
    providers,
    pulls,
    routing,
    users,
    workers,
)

router = APIRouter()
for _tab in (
    health,
    login,
    users,
    home,
    routing,
    api_keys,
    providers,
    benchmarks,
    pulls,
    model_aliases,
    workers,
    audit,
    changes,
    hf_archive,
):
    router.include_router(_tab.router)
