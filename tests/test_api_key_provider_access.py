"""API keys limited to chosen providers, never routed to any other."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI
from pytest_httpx import HTTPXMock
from starlette.requests import Request

from llama_router.auth import (
    generate_api_key,
    key_prefix,
    routing_preferences_from_request,
)
from llama_router.dashboard.auth_core import AUTH_COOKIE, hash_password, sign_session
from llama_router.dashboard.middleware import invalidate_dashboard_user_count_cache
from llama_router.database import Database
from llama_router.llamacpp_api import deps as v1_deps
from llama_router.llamacpp_api.app import app as v1_app
from llama_router.models import (
    BenchmarkResult,
    Provider,
    ProviderModel,
    ProviderProtocol,
    ProviderStatus,
)
from llama_router.provider_manager import ProviderManager
from llama_router.provider_secrets import key_hash, session_signing_key
from llama_router.router import (
    PinUnavailableError,
    ProvidersUnavailableError,
    Router,
    RoutingPreferences,
)

CHAT = "/v1/chat/completions"
FAST = "http://fast.test:8080"
SLOW = "http://slow.test:8080"

DashClient = tuple[httpx.AsyncClient, Database]


@pytest.fixture
async def pm(db: Database) -> AsyncIterator[ProviderManager]:
    manager = ProviderManager(db)
    yield manager
    await manager.stop()


async def _provider(
    db: Database,
    pm: ProviderManager,
    name: str,
    url: str,
    models: list[str],
    startup: float = 100.0,
) -> Provider:
    added = await db.add_provider(name, ProviderProtocol.OPENAI)
    pid = added.require_id()
    await db.add_address(pid, url, is_preferred=True)
    await db.update_provider_status(pid, ProviderStatus.IDLE)
    await db.set_provider_models(
        pid, [ProviderModel(provider_id=pid, name=m) for m in models]
    )
    for m in models:
        await db.save_benchmark(
            BenchmarkResult(
                provider_id=pid,
                model_name=m,
                protocol="openai",
                startup_time_ms=startup,
                tokens_per_second=50.0,
            )
        )
    p = await db.get_provider(pid)
    assert p is not None
    await pm._rebuild_clients(p)
    return p


async def _key(db: Database, owner: int | None = None) -> tuple[int, str]:
    plain = generate_api_key()
    key_id = await db.create_api_key(
        key_prefix(plain), key_hash(plain), "balanced", True, owner_user_id=owner
    )
    return key_id, plain


def _only(*providers: Provider, **kw: object) -> RoutingPreferences:
    return RoutingPreferences(
        allowed_providers=frozenset(p.require_id() for p in providers),
        **kw,  # type: ignore[arg-type]
    )


Setup = tuple[Router, Provider, Provider]


@pytest.fixture
async def setup(db: Database, pm: ProviderManager) -> Setup:
    """fast serves chat and small; slow serves chat and big. Unlimited,
    chat goes to fast."""
    fast = await _provider(db, pm, "fast", FAST, ["chat", "small"])
    slow = await _provider(db, pm, "slow", SLOW, ["chat", "big"], startup=5000.0)
    rt = Router(db, pm)
    await rt.rebuild()
    return rt, fast, slow


# --- Routing ---


async def test_goes_only_to_the_keys_providers(setup: Setup) -> None:
    rt, fast, slow = setup
    best = await rt.route("chat", CHAT, RoutingPreferences())
    assert best is not None
    assert best.provider.id == fast.id
    r = await rt.route("chat", CHAT, _only(slow))
    assert r is not None
    assert r.provider.id == slow.id
    r = await rt.route("chat", CHAT, _only(fast, slow))
    assert r is not None
    assert r.provider.id == fast.id


async def test_refused_rather_than_sent_to_another_provider(setup: Setup) -> None:
    rt, _, slow = setup
    with pytest.raises(ProvidersUnavailableError) as err:
        await rt.route("small", CHAT, _only(slow))
    assert err.value.model == "small"
    assert "never routed to other providers" in str(err.value)
    # A pin refusal to every caller that handles one (HTTP 503).
    assert isinstance(err.value, PinUnavailableError)


async def test_refused_even_when_fallback_is_allowed(
    db: Database, setup: Setup
) -> None:
    rt, _, slow = setup
    await db.set_model_fallback("small", "big")
    await rt.rebuild()
    # The fallback model is on the key's provider: that's fine.
    r = await rt.route("small", CHAT, _only(slow))
    assert r is not None
    assert (r.provider.id, r.resolved_model) == (slow.id, "big")
    # A model served only elsewhere is refused, not sent there.
    rt_fast = _only(setup[1])
    with pytest.raises(ProvidersUnavailableError):
        await rt.route("big", CHAT, rt_fast)


async def test_unknown_model_is_not_found_not_refused(setup: Setup) -> None:
    rt, _, slow = setup
    assert await rt.route("nobody-serves-this", CHAT, _only(slow)) is None


async def test_failover_stays_within_the_keys_providers(setup: Setup) -> None:
    rt, fast, slow = setup
    with pytest.raises(ProvidersUnavailableError) as err:
        await rt.route(
            "chat", CHAT, _only(slow), exclude=frozenset({slow.require_id()})
        )
    assert "already failed" in err.value.reason
    r = await rt.route(
        "chat", CHAT, _only(fast, slow), exclude=frozenset({fast.require_id()})
    )
    assert r is not None
    assert r.provider.id == slow.id


async def test_offline_provider_is_refused(db: Database, setup: Setup) -> None:
    rt, fast, slow = setup
    await db.update_provider_status(slow.require_id(), ProviderStatus.OFFLINE)
    await rt.rebuild()
    with pytest.raises(ProvidersUnavailableError):
        await rt.route("chat", CHAT, _only(slow))
    r = await rt.route("chat", CHAT, _only(fast))
    assert r is not None
    assert r.provider.id == fast.id


async def test_a_pin_outside_the_list_never_widens_it(setup: Setup) -> None:
    rt, fast, slow = setup
    pins = {"chat": fast.require_id()}
    r = await rt.route("chat", CHAT, _only(slow, pinned_providers=pins))
    assert r is not None
    assert r.provider.id == slow.id
    with pytest.raises(PinUnavailableError) as err:
        await rt.route(
            "chat", CHAT, _only(slow, pinned_providers=pins, strict_pins=True)
        )
    assert "not one of the key's providers" in err.value.reason


async def test_chaos_mode_picks_only_the_keys_providers(setup: Setup) -> None:
    rt, _, slow = setup
    for _ in range(20):
        r = await rt.route("chat", CHAT, _only(slow, mode="chaos"))
        assert r is not None
        assert r.provider.id == slow.id


async def test_hub_asking_for_another_provider_is_refused(setup: Setup) -> None:
    rt, fast, slow = setup
    prefs = _only(slow, hub_only=True, hub_provider=fast.require_id())
    with pytest.raises(ProvidersUnavailableError):
        await rt.route("chat", CHAT, prefs)


async def test_table_ranks_within_the_providers_and_memoizes(setup: Setup) -> None:
    rt, fast, slow = setup
    table = await rt.current_table()
    mine = frozenset({slow.require_id()})
    ranked = table.ranked_for("chat", CHAT, "balanced", providers=mine)
    assert [c.provider_id for c in ranked] == [slow.id]
    assert table.ranked_for("chat", CHAT, "balanced", providers=mine) is ranked
    assert table.ranked_for("small", CHAT, "balanced", providers=mine) == ()
    # Unknown names are not memoized.
    table.ranked_for("nope", CHAT, "balanced", providers=mine)
    assert all(k[0] != "nope" for k in table.ranked_for_providers)
    assert table.ranked_for("chat", CHAT, "balanced")[0].provider_id == fast.id


async def test_route_explorer_shows_the_limit(setup: Setup) -> None:
    rt, fast, slow = setup
    out = await rt.explain("chat", CHAT, _only(slow))
    assert out["request"]["allowed_providers"] == [slow.id]
    assert out["chosen"]["provider_id"] == slow.id
    rows = {r["provider_id"]: r for r in out["steps"][0]["candidates"]}
    assert rows[fast.id]["excluded"] == "provider is not one of the key's providers"

    refused = await rt.explain("small", CHAT, _only(slow))
    assert refused["chosen"] is None
    assert refused["refused"]["status"] == 503
    assert refused["summary"].startswith("Refused (HTTP 503)")


# --- Storage and resolving a key ---


async def test_list_is_stored_replaced_and_cleared(db: Database, setup: Setup) -> None:
    _, fast, slow = setup
    key_id, _ = await _key(db)
    assert await db.get_api_key_provider_access(key_id) == {
        "restricted": False,
        "providers": [],
    }
    ids = [slow.require_id(), fast.require_id(), slow.require_id()]
    assert await db.set_api_key_provider_access(key_id, True, ids)
    assert await db.get_api_key_provider_access(key_id) == {
        "restricted": True,
        "providers": [{"id": fast.id, "name": "fast"}, {"id": slow.id, "name": "slow"}],
    }
    [row] = await db.list_api_keys()
    assert (row["restrict_providers"], row["allowed_provider_count"]) == (True, 2)

    await db.set_api_key_provider_access(key_id, False, ids)
    assert await db.get_api_key_provider_access(key_id) == {
        "restricted": False,
        "providers": [],
    }
    assert not await db.set_api_key_provider_access(key_id + 99, True, [])
    assert await db.get_api_key_provider_access(key_id + 99) is None


async def test_deleting_a_provider_narrows_never_widens(
    db: Database, setup: Setup
) -> None:
    _, _, slow = setup
    key_id, _ = await _key(db)
    await db.set_api_key_provider_access(key_id, True, [slow.require_id()])
    await db.remove_provider(slow.require_id())
    assert await db.get_api_key_provider_access(key_id) == {
        "restricted": True,
        "providers": [],
    }


def _key_request(key: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/chat",
            "headers": [(b"api-key", key.encode())],
        }
    )


async def test_key_carries_its_providers(db: Database, setup: Setup) -> None:
    _, _, slow = setup
    await db.set_allow_unauthenticated(False)
    key_id, plain = await _key(db)
    prefs = await routing_preferences_from_request(db, _key_request(plain))
    assert prefs is not None
    assert prefs.allowed_providers is None
    await db.set_api_key_provider_access(key_id, True, [slow.require_id()])
    prefs = await routing_preferences_from_request(db, _key_request(plain))
    assert prefs is not None
    assert prefs.allowed_providers == frozenset({slow.id})


# --- The OpenAI API ---


def _client(app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://router")


async def test_request_is_served_by_the_keys_provider_or_refused(
    db: Database, pm: ProviderManager, setup: Setup, httpx_mock: HTTPXMock
) -> None:
    rt, _, slow = setup
    await db.set_allow_unauthenticated(False)
    key_id, plain = await _key(db)
    await db.set_api_key_provider_access(key_id, True, [slow.require_id()])
    v1_deps.init(db, pm, rt)
    httpx_mock.add_response(url=SLOW + CHAT, json={"choices": []})
    async with _client(v1_app) as c:
        ok = await c.post(
            CHAT,
            json={"model": "chat", "messages": [], "stream": False},
            headers={"API-KEY": plain},
        )
        refused = await c.post(
            CHAT,
            json={"model": "small", "messages": [], "stream": False},
            headers={"API-KEY": plain},
        )
    assert ok.status_code == 200
    assert refused.status_code == 503
    assert "never routed to other providers" in refused.json()["detail"]
    assert [str(r.url) for r in httpx_mock.get_requests()] == [SLOW + CHAT]


async def test_upstream_failure_does_not_fail_over_elsewhere(
    db: Database, pm: ProviderManager, setup: Setup, httpx_mock: HTTPXMock
) -> None:
    rt, _, slow = setup
    await db.set_allow_unauthenticated(False)
    key_id, plain = await _key(db)
    await db.set_api_key_provider_access(key_id, True, [slow.require_id()])
    v1_deps.init(db, pm, rt)
    httpx_mock.add_exception(httpx.ConnectError("down"), url=SLOW + CHAT)
    async with _client(v1_app) as c:
        resp = await c.post(
            CHAT,
            json={"model": "chat", "messages": [], "stream": False},
            headers={"API-KEY": plain},
        )
    assert resp.status_code >= 500
    assert all(str(r.url).startswith(SLOW) for r in httpx_mock.get_requests())


# --- The dashboard API ---


def _as(user_id: int) -> dict[str, str]:
    token = sign_session(user_id, session_signing_key())
    return {"Cookie": f"{AUTH_COOKIE}={token}"}


async def _users(db: Database) -> tuple[int, int, int]:
    admin = await db.create_dashboard_user("adm", hash_password("pw-123456789"), True)
    ann = await db.create_dashboard_user("ann", hash_password("pw-123456789"), False)
    bob = await db.create_dashboard_user("bob", hash_password("pw-123456789"), False)
    invalidate_dashboard_user_count_cache()
    return admin, ann, bob


async def test_admin_sets_providers_on_create_and_edit(
    dash_client: DashClient,
) -> None:
    c, db = dash_client
    admin, _, _ = await _users(db)
    p = (await db.add_provider("p")).require_id()
    q = (await db.add_provider("q")).require_id()

    resp = await c.post(
        "/api/keys/generate", json={"allowed_providers": [p]}, headers=_as(admin)
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_providers"] == [p]
    key_id = resp.json()["id"]
    got = (await c.get(f"/api/keys/{key_id}", headers=_as(admin))).json()
    assert got["allowed_providers"] == [{"id": p, "name": "p"}]

    resp = await c.patch(
        f"/api/keys/{key_id}", json={"allowed_providers": [q, p]}, headers=_as(admin)
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_providers"] == [
        {"id": p, "name": "p"},
        {"id": q, "name": "q"},
    ]
    # Other edits leave the list alone.
    resp = await c.patch(f"/api/keys/{key_id}", json={"label": "x"}, headers=_as(admin))
    assert len(resp.json()["allowed_providers"]) == 2

    resp = await c.patch(
        f"/api/keys/{key_id}", json={"allowed_providers": None}, headers=_as(admin)
    )
    assert resp.json()["allowed_providers"] is None
    assert resp.json()["restrict_providers"] is False

    resp = await c.post("/api/keys/generate", json={}, headers=_as(admin))
    other = (await c.get(f"/api/keys/{resp.json()['id']}", headers=_as(admin))).json()
    assert other["allowed_providers"] is None


@pytest.mark.parametrize(
    "value", ["p", {"ids": [1]}, [999], ["1"], [True], list(range(501))]
)
async def test_bad_provider_list_is_400(dash_client: DashClient, value: object) -> None:
    c, db = dash_client
    admin, _, _ = await _users(db)
    key_id, _ = await _key(db)
    resp = await c.patch(
        f"/api/keys/{key_id}", json={"allowed_providers": value}, headers=_as(admin)
    )
    assert resp.status_code == 400
    resp = await c.post(
        "/api/keys/generate", json={"allowed_providers": value}, headers=_as(admin)
    )
    assert resp.status_code == 400
    assert len(await db.list_api_keys()) == 1


async def test_users_limit_their_own_keys_and_pins_follow(
    dash_client: DashClient,
) -> None:
    c, db = dash_client
    _, ann, bob = await _users(db)
    p = (await db.add_provider("p")).require_id()
    q = (await db.add_provider("q")).require_id()
    for pid in (p, q):
        await db.set_provider_models(pid, [ProviderModel(provider_id=pid, name="m")])

    resp = await c.post(
        "/api/my-keys", json={"allowed_providers": [p]}, headers=_as(ann)
    )
    assert resp.status_code == 200, resp.text
    key_id = resp.json()["id"]
    mine = (await c.get(f"/api/my-keys/{key_id}", headers=_as(ann))).json()
    assert mine["allowed_providers"] == [{"id": p, "name": "p"}]

    # A pin can't name a provider outside the list.
    resp = await c.post(
        f"/api/my-keys/{key_id}/pins",
        json={"model_name": "m", "provider_id": q},
        headers=_as(ann),
    )
    assert resp.status_code == 400
    assert "may not use provider q" in resp.json()["detail"]
    resp = await c.post(
        f"/api/my-keys/{key_id}/pins",
        json={"model_name": "m", "provider_id": p},
        headers=_as(ann),
    )
    assert resp.status_code == 200

    resp = await c.patch(
        f"/api/my-keys/{key_id}", json={"allowed_providers": [q]}, headers=_as(ann)
    )
    assert resp.json()["allowed_providers"] == [{"id": q, "name": "q"}]

    resp = await c.patch(
        f"/api/my-keys/{key_id}", json={"allowed_providers": None}, headers=_as(bob)
    )
    assert resp.status_code == 404
    access = await db.get_api_key_provider_access(key_id)
    assert access is not None
    assert access["restricted"] is True


async def test_pages_have_the_provider_picker(dash_client: DashClient) -> None:
    c, db = dash_client
    admin, ann, _ = await _users(db)
    p = (await db.add_provider("p")).require_id()
    key_id, _ = await _key(db)
    await db.set_api_key_provider_access(key_id, True, [p])
    page = await c.get("/", headers=_as(admin))
    assert "new-key-providers-picker" in page.text
    assert "edit-key-providers-picker" in page.text
    assert "1 provider<" in page.text
    page = await c.get("/my-keys", headers=_as(ann))
    assert "my-key-providers-picker" in page.text
    assert "my-edit-providers-picker" in page.text
