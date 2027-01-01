"""Models a client can ask for: served models plus usable model groups."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable
from typing import Any

from .database import Database
from .models import ProviderModel, ProviderStatus
from .router import Router
from .routing_table import ModelAccess, RoutingInputs, RoutingTable, load_inputs


async def listed_models(
    db: Database,
    router: Router | None,
    *,
    hub_only: bool = False,
    provider_id: int | None = None,
    access: ModelAccess | None = None,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    """Rows for ``/api/tags`` and ``/v1/models``, sorted by name.

    Providers private to *owner_user_id* count; other users' are left out.
    With *access* (an API key limited to some models and groups) only what
    the key may use is listed. With *owner_user_id* (the key's owner) their
    private groups are listed too, hiding anything of the same name.

    Served models and groups come from the inputs of the current routing
    table, so listing reads no rows. A group appears once at least one member
    can be served (for a hub, by a provider shared with it). Every group
    hides a served model of the same name, usable or not, because routing
    sends that name to the group. With *provider_id* (a hub asking about one
    provider) only that provider's models are listed, and no groups.
    """
    exclude = router.hub_loopback_ids() if hub_only and router else None
    # A hub gets nobody's private providers.
    viewer = None if hub_only else owner_user_id
    table = (await router.current_table()).view(viewer) if router is not None else None
    inputs = router.inputs if router is not None else None
    if inputs is None:
        models = await db.list_all_models(
            hub_only=hub_only,
            exclude_ids=exclude,
            only_id=provider_id,
            user_id=viewer,
        )
    else:
        models = served_models(
            inputs,
            hub_only=hub_only,
            exclude_ids=exclude,
            only_id=provider_id,
            user_id=viewer,
        )
    if table is None or provider_id is not None:
        return _allowed(models, table, access)
    # Every private group name of the owner, served now or not: routing
    # sends that name to their group either way, as it does for shared ones.
    mine = (
        set(table.user_groups.get(owner_user_id, ()))
        if owner_user_id is not None and not hub_only
        else set()
    )
    if not table.groups and not mine:
        return _allowed(models, table, access)
    rows = [m for m in models if m["name"] not in table.groups]
    rows += table.group_listing(hub_only)
    if mine:
        rows = [m for m in rows if m["name"] not in mine]
        rows += table.private_listing(owner_user_id, hub_only)
    rows.sort(key=lambda m: str(m["name"]))
    return _allowed(rows, table, access, owner_user_id)


def _allowed(
    rows: list[dict[str, Any]],
    table: RoutingTable | None,
    access: ModelAccess | None,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    if access is None:
        return rows
    if table is None:
        # No routing table yet: names only, without aliases.
        names = access.models | access.groups
        return [m for m in rows if m["name"] in names]
    return [m for m in rows if table.allows(access, str(m["name"]), owner_user_id)]


async def key_allows(
    router: Router | None,
    access: ModelAccess | None,
    name: str,
    owner_user_id: int | None = None,
) -> bool:
    """Whether a key limited to *access* (None: any) may use *name*."""
    if access is None:
        return True
    table = await router.current_table() if router is not None else None
    if table is None:
        return name in access.models or name in access.groups
    return table.allows(access, name, owner_user_id)


def served_models(
    inputs: RoutingInputs,
    *,
    hub_only: bool = False,
    exclude_ids: Iterable[int] | None = None,
    only_id: int | None = None,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    """What ``Database.list_all_models`` returns, built from routing inputs:
    models of online providers, one row per name (the lowest model ID wins),
    without the providers private to anyone but *user_id*.
    """
    skip = set(exclude_ids or ())
    best: dict[str, Any] = {}
    for p in inputs.providers:
        if p.id is None or p.status == ProviderStatus.OFFLINE:
            continue
        if (hub_only and not p.hub_shared) or p.id in skip:
            continue
        if not p.visible_to(user_id):
            continue
        if only_id is not None and p.id != only_id:
            continue
        for m in inputs.models.get(p.id, []):
            cur = best.get(m.name)
            if cur is None or (m.id or 0) < (cur.id or 0):
                best[m.name] = m
    return [_row(m) for _, m in sorted(best.items())]


def _row(m: ProviderModel) -> dict[str, Any]:
    return {
        "name": m.name,
        "size": m.size,
        "digest": m.digest,
        "modified_at": m.modified_at,
        "details": m.details or {},
    }


async def offline_models(
    db: Database,
    router: Router | None,
    listed: Collection[str],
    *,
    provider_id: int | None = None,
    access: ModelAccess | None = None,
) -> list[dict[str, Any]]:
    """What a hub would be listed besides *listed* if every provider shared
    with it were up, shaped like :func:`listed_models`' rows.

    Without this a hub cannot tell a model whose provider is down for now
    from one that was removed. A group none of whose members is served counts
    when a member is among them.
    """
    table = (await router.current_table()).view(None) if router is not None else None
    inputs = router.inputs if router is not None else None
    if inputs is None:
        inputs = await load_inputs(db)
    skip = router.hub_loopback_ids() if router is not None else set()
    groups = table.groups if table is not None else {}
    down: dict[str, dict[str, Any]] = {}
    for p in inputs.providers:
        if p.id is None or p.id in skip or not p.hub_shared or not p.visible_to(None):
            continue
        if provider_id is not None and p.id != provider_id:
            continue
        rows = list(inputs.offline_models.get(p.id, ()))
        if p.status == ProviderStatus.OFFLINE:
            rows += inputs.models.get(p.id, ())
        for m in rows:
            row = _row(m)
            row["details"] = {
                k: v for k, v in row["details"].items() if not k.startswith("_")
            }
            down.setdefault(m.name, row)
    out = {n: r for n, r in down.items() if n not in listed}
    if provider_id is None:
        # A group hides a model of its name, up or down.
        out = {n: r for n, r in out.items() if n not in groups}
        for g in inputs.groups:
            if g.name in listed or g.name not in groups:
                continue
            if any(m.model_name in down for m in g.members):
                out[g.name] = {
                    "name": g.name,
                    "size": 0,
                    "digest": "",
                    "modified_at": None,
                    "details": {"family": "group", "group": True},
                }
    return _allowed([r for _, r in sorted(out.items())], table, access)


async def hub_listing_digest(
    db: Database, router: Router, provider_id: int | None = None
) -> str:
    """Changes whenever what a hub is listed does: a model came, went, was
    replaced, or went offline or came back."""
    rows = await listed_models(db, router, hub_only=True, provider_id=provider_id)
    down = await offline_models(
        db, router, {str(m["name"]) for m in rows}, provider_id=provider_id
    )
    key = [[[m["name"], m["digest"], m["size"]] for m in part] for part in (rows, down)]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
