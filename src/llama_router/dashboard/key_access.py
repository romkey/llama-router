"""Which models, model groups and providers an API key may use, for the
dashboard API.

A request body carries it as ``allowed``: ``null`` for any model, or
``{"models": [names], "groups": [group ids]}`` to limit the key to those.
A model is allowed under any of its aliases; a group by its own name only,
not its members by theirs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException

from ..database import Database

MODEL_NAME_MAX = 255
# More than any real key needs; keeps one request from writing thousands of rows.
MAX_ENTRIES = 500


@dataclass(frozen=True, slots=True)
class AccessSpec:
    restricted: bool
    models: tuple[str, ...] = ()
    group_ids: tuple[int, ...] = ()


UNRESTRICTED = AccessSpec(restricted=False)


def _model_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise HTTPException(status_code=400, detail="allowed.models must be names")
    name = raw.strip()
    if not name:
        raise HTTPException(status_code=400, detail="allowed.models has a blank name")
    if len(name) > MODEL_NAME_MAX or not name.isprintable():
        raise HTTPException(
            status_code=400,
            detail=(
                f"allowed model names must be printable and at most "
                f"{MODEL_NAME_MAX} characters"
            ),
        )
    return name


def _group_id(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise HTTPException(status_code=400, detail="allowed.groups must be group ids")
    return raw


async def parse_access(db: Database, raw: Any) -> AccessSpec:
    """Validate a body's ``allowed`` value. Group ids must exist; model names
    needn't be served right now (their provider may be offline)."""
    if raw is None:
        return UNRESTRICTED
    if not isinstance(raw, dict):
        raise HTTPException(
            status_code=400,
            detail="allowed must be null or {models: [...], groups: [...]}",
        )
    models_raw = raw.get("models") or []
    groups_raw = raw.get("groups") or []
    if not isinstance(models_raw, list) or not isinstance(groups_raw, list):
        raise HTTPException(
            status_code=400, detail="allowed.models and allowed.groups must be lists"
        )
    if len(models_raw) + len(groups_raw) > MAX_ENTRIES:
        raise HTTPException(
            status_code=400, detail=f"allowed may list at most {MAX_ENTRIES} entries"
        )
    models = tuple(dict.fromkeys(_model_name(m) for m in models_raw))
    group_ids = tuple(dict.fromkeys(_group_id(g) for g in groups_raw))
    if group_ids:
        known = {g.id for g in await db.list_model_groups()}
        missing = [g for g in group_ids if g not in known]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"No model group with id {', '.join(map(str, missing))}",
            )
    return AccessSpec(restricted=True, models=models, group_ids=group_ids)


async def store_access(db: Database, key_id: int, spec: AccessSpec) -> None:
    await db.set_api_key_access(
        key_id, spec.restricted, list(spec.models), list(spec.group_ids)
    )


async def access_json(db: Database, key_id: int) -> dict[str, Any] | None:
    """The key's ``allowed`` value as the API returns it: None for any model."""
    access = await db.get_api_key_access(key_id)
    if access is None or not access["restricted"]:
        return None
    return {"models": access["models"], "groups": access["groups"]}


async def with_access(db: Database, key: dict[str, Any]) -> dict[str, Any]:
    """*key* (a ``list_api_keys`` row) with its ``allowed`` and
    ``allowed_providers`` values."""
    key_id = int(key["id"])
    return {
        **key,
        "allowed": await access_json(db, key_id),
        "allowed_providers": await provider_access_json(db, key_id),
    }


# Providers: ``allowed_providers`` is ``null`` for any provider, or a list of
# provider ids. A limited key is only ever routed to those; when none of
# them can serve a request, it is refused rather than sent elsewhere.


async def parse_provider_access(
    db: Database, raw: Any, *, owner: int | None = None, key_id: int | None = None
) -> tuple[int, ...] | None:
    """Validate a body's ``allowed_providers`` value: None for any provider,
    or the ids (which must exist) the key is limited to. With *owner* (a user
    editing their own key) they must be providers that user may use, or ones
    already on the key *key_id*."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=400,
            detail="allowed_providers must be null or a list of provider ids",
        )
    if len(raw) > MAX_ENTRIES:
        raise HTTPException(
            status_code=400,
            detail=f"allowed_providers may list at most {MAX_ENTRIES} providers",
        )
    for p in raw:
        if isinstance(p, bool) or not isinstance(p, int):
            raise HTTPException(
                status_code=400, detail="allowed_providers must be provider ids"
            )
    ids = tuple(dict.fromkeys(raw))
    if ids:
        providers = await db.list_providers()
        known = {p.id for p in providers if owner is None or p.visible_to(owner)}
        if key_id is not None:
            held = await db.get_api_key_provider_access(key_id)
            known |= {p["id"] for p in held["providers"]} if held else set()
        missing = [p for p in ids if p not in known]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"No provider with id {', '.join(map(str, missing))}",
            )
    return ids


async def store_provider_access(
    db: Database, key_id: int, provider_ids: tuple[int, ...] | None
) -> None:
    await db.set_api_key_provider_access(
        key_id, provider_ids is not None, list(provider_ids or ())
    )


async def provider_access_json(
    db: Database, key_id: int
) -> list[dict[str, Any]] | None:
    """The key's ``allowed_providers`` as the API returns it: None for any
    provider, else ``[{"id", "name"}]``."""
    access = await db.get_api_key_provider_access(key_id)
    if access is None or not access["restricted"]:
        return None
    return list(access["providers"])


async def provider_allowed(db: Database, key_id: int, provider_id: int) -> bool:
    """Whether the key may use the provider (keys not limited may use any)."""
    access = await db.get_api_key_provider_access(key_id)
    if access is None or not access["restricted"]:
        return True
    return any(p["id"] == provider_id for p in access["providers"])


async def allowable(db: Database, served: list[str]) -> dict[str, Any]:
    """What a key can be limited to: model groups (id, name, members) and
    the model names served now (*served*)."""
    groups = await db.list_model_groups()
    group_names = {g.name for g in groups}
    return {
        "groups": [
            {
                "id": g.id,
                "name": g.name,
                "members": [m.model_name for m in g.members],
            }
            for g in groups
        ],
        "models": sorted(n for n in set(served) if n not in group_names),
    }
