"""A worker's provider going offline, as its hub sees it.

Two whole routers in one process, joined by a real socket: the hub, and a
worker whose own router serves the hub's jobs from two Ollama servers.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse

from llama_router import router_identity
from llama_router.api import deps as api_deps
from llama_router.api.app import app as api_app
from llama_router.catalog_digest import record_changes
from llama_router.config import settings
from llama_router.dashboard import deps as dash_deps
from llama_router.database import Database
from llama_router.llamacpp_api import deps as v1_deps
from llama_router.models import MODEL_OFFLINE, ProviderModel, ProviderStatus
from llama_router.provider_manager import ProviderManager
from llama_router.router import Router, RoutingPreferences
from llama_router.worker_link import hub as hub_mod
from llama_router.worker_link import protocol as p
from llama_router.worker_link import worker as worker_mod
from llama_router.worker_link.hub import (
    WorkerConnection,
    generate_worker_token,
    worker_token_hash,
    worker_token_prefix,
)
from llama_router.worker_link.worker import WorkerLinkManager

from .test_worker_link import _serve, _stop, _wait_for

CHAT = "/api/chat"


class Backend:
    """An Ollama server that can be switched off."""

    def __init__(self, *models: str) -> None:
        self.models = list(models)
        self.up = True
        self.app = FastAPI()

        @self.app.get("/api/{what}")
        async def answer(what: str) -> JSONResponse:
            if not self.up:
                return JSONResponse({"error": "down"}, status_code=503)
            if what == "tags":
                rows = [{"name": m, "size": 1} for m in self.models]
                return JSONResponse({"models": rows})
            return JSONResponse({"version": "1", "models": []})


@dataclass
class Side:
    db: Database
    pm: ProviderManager
    rt: Router

    async def close(self) -> None:
        await self.pm.stop()
        await self.db.close()


async def _side(url: str) -> Side:
    db = Database(url)
    await db.connect()
    pm = ProviderManager(db)
    rt = Router(db, pm)
    pm.attach_router(rt)
    return Side(db, pm, rt)


@dataclass
class Pair:
    hub: Side
    worker: Side
    link: WorkerLinkManager
    gpu: Backend
    npu: Backend
    gpu_id: int
    npu_id: int
    # The worker's row on the hub.
    pid: int

    async def connect(self, expose: str) -> None:
        await self.link.save_expose(expose)

    async def models(self, pid: int) -> dict[str, bool]:
        """The hub's models of a provider, and whether each is up."""
        rows = await self.hub.db.get_provider_models(pid)
        return {m.name: not m.offline for m in rows}

    async def child(self, name: str) -> Any:
        rows = await self.hub.db.list_worker_children(self.pid)
        return next((c for c in rows if c.name == f"box/{name}"), None)

    async def child_is(self, name: str, status: ProviderStatus) -> bool:
        child = await self.child(name)
        return child is not None and child.status == status

    async def route(self, model: str) -> Any:
        return await self.hub.rt.route(model, CHAT)


@pytest_asyncio.fixture
async def pair(
    database_url: str,
    tmp_path: Path,
    _migrated_sqlite: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[Pair]:
    monkeypatch.setattr(
        router_identity, "_router_id", "b" * 8 + "-bbbb-4bbb-8bbb-" + "b" * 12
    )
    monkeypatch.setattr(router_identity, "_hub_id", None)
    # Both routers send the one ID this process has, so it always looks a loop.
    monkeypatch.setattr(router_identity, "loop_reason", lambda path: None)
    monkeypatch.setattr(router_identity, "_hub_listeners", [])
    hub_rid = "a" * 8 + "-aaaa-4aaa-8aaa-" + "a" * 12
    monkeypatch.setattr(
        hub_mod,
        "router_identity",
        SimpleNamespace(router_id=lambda: hub_rid, parse_id=router_identity.parse_id),
    )
    monkeypatch.setattr(settings, "worker_catalog_min_interval_seconds", 0.0)
    monkeypatch.setattr(settings, "worker_llamacpp_url", "none")
    monkeypatch.setattr(settings, "auto_probe_enabled", False)
    monkeypatch.setattr(worker_mod, "_CATALOG_INTERVAL", 0.05)

    worker_db = tmp_path / "worker.db"
    with contextlib.closing(sqlite3.connect(_migrated_sqlite)) as con:
        con.execute("VACUUM INTO ?", (str(worker_db),))
    hub, worker = await _side(database_url), await _side(str(worker_db))
    await worker.db.set_allow_unauthenticated(True)
    api_deps.init(worker.db, worker.pm, worker.rt)
    v1_deps.init(worker.db, worker.pm, worker.rt)

    hub_app = FastAPI()

    @hub_app.websocket(p.WS_PATH)
    async def socket(websocket: WebSocket) -> None:
        await hub.pm.worker_hub.serve(websocket, hub.db)

    gpu, npu = Backend("big:70b", "both:7b"), Backend("small:1b", "both:7b")
    servers = [await _serve(a) for a in (gpu.app, npu.app, hub_app, api_app)]
    ports = [port for _, _, port in servers]
    monkeypatch.setattr(settings, "api_port", ports[3])

    ids = []
    for name, port in zip(("gpu", "npu"), ports, strict=False):
        prov = await worker.pm.add_provider(name, f"http://127.0.0.1:{port}")
        ids.append(prov.require_id())
    row = await hub.pm.add_worker_provider("box")
    token = generate_worker_token()
    await hub.db.create_worker(
        "box", worker_token_hash(token), worker_token_prefix(token), row.require_id()
    )
    link = WorkerLinkManager(worker.db, worker.pm)
    await worker.db.set_app_setting(link.DB_HUB_URL, f"http://127.0.0.1:{ports[2]}")
    await worker.db.set_app_setting(link.DB_TOKEN, token)

    yield Pair(hub, worker, link, gpu, npu, ids[0], ids[1], row.require_id())

    await link.stop()
    await hub.pm.worker_hub.close_all()
    for server, task, _ in servers:
        await _stop(server, task)
    await hub.close()
    await worker.close()


async def _worker_check(pair: Pair) -> None:
    """The worker's own health loop comes round."""
    await pair.worker.pm._run_health_checks()


async def test_shared_one_by_one_an_offline_provider_keeps_its_models(
    pair: Pair,
) -> None:
    await pair.connect(p.EXPOSE_INDIVIDUAL)
    await _wait_for(lambda: pair.child_is("gpu", ProviderStatus.IDLE))
    await _wait_for(lambda: pair.child_is("npu", ProviderStatus.IDLE))
    gpu = await pair.child("gpu")
    assert await record_changes(pair.hub.db) == 0  # the first snapshot
    assert (await pair.route("big:70b")).provider.id == gpu.id

    pair.gpu.up = False
    await _worker_check(pair)
    await _wait_for(lambda: pair.child_is("gpu", ProviderStatus.OFFLINE))
    info = await pair.hub.pm.get_provider_info(gpu.id)
    assert info is not None
    assert info.status_detail == "offline on the worker: no address responded"
    # The worker and its other provider are unaffected; nothing was removed.
    assert (await pair.hub.db.get_provider(pair.pid)).status == ProviderStatus.IDLE  # type: ignore[union-attr]
    assert await pair.child_is("npu", ProviderStatus.IDLE)
    assert set(await pair.models(gpu.id)) == {"big:70b", "both:7b"}
    assert await record_changes(pair.hub.db) == 0
    assert await pair.route("big:70b") is None

    # The hub's own check and a refresh agree, though the worker answers.
    assert await pair.hub.pm.check_provider(gpu) == ProviderStatus.OFFLINE
    assert await pair.hub.pm.refresh_provider(gpu.id) == ProviderStatus.OFFLINE
    info = await pair.hub.pm.get_provider_info(gpu.id)
    assert info is not None
    assert info.status_detail == "offline on the worker: no address responded"
    assert set(await pair.models(gpu.id)) == {"big:70b", "both:7b"}

    pair.gpu.up = True
    await _worker_check(pair)
    await _wait_for(lambda: pair.child_is("gpu", ProviderStatus.IDLE))
    assert await pair.models(gpu.id) == {"big:70b": True, "both:7b": True}
    assert (await pair.route("big:70b")).provider.id == gpu.id
    assert await record_changes(pair.hub.db) == 0


async def test_shared_as_one_an_offline_provider_keeps_its_models(pair: Pair) -> None:
    await pair.connect(p.EXPOSE_COMBINED)

    async def models_are(want: dict[str, bool]) -> bool:
        return await pair.models(pair.pid) == want

    everything = {"big:70b": True, "both:7b": True, "small:1b": True}
    await _wait_for(lambda: models_are(everything))
    await record_changes(pair.hub.db)

    pair.gpu.up = False
    await _worker_check(pair)
    # A model another provider has too stays up.
    await _wait_for(lambda: models_are({**everything, "big:70b": False}))
    assert await record_changes(pair.hub.db) == 0
    info = await pair.hub.pm.get_provider_info(pair.pid)
    assert info is not None
    assert info.provider.status == ProviderStatus.IDLE
    assert info.status_detail == "1 model offline on the worker"
    assert await pair.route("big:70b") is None
    assert await pair.route("both:7b") is not None
    assert {m["name"] for m in await pair.hub.db.list_all_models()} == {
        "both:7b",
        "small:1b",
    }

    # Everything down: the worker itself is still online.
    pair.npu.up = False
    await _worker_check(pair)
    await _wait_for(lambda: models_are(dict.fromkeys(everything, False)))
    assert await pair.hub.pm.refresh_provider(pair.pid) == ProviderStatus.IDLE
    assert await record_changes(pair.hub.db) == 0

    pair.gpu.up = pair.npu.up = True
    await _worker_check(pair)
    await _wait_for(lambda: models_are(everything))

    # A model that is really gone is removed.
    pair.npu.models.remove("small:1b")
    await pair.hub.pm.refresh_provider(pair.pid)
    assert set(await pair.models(pair.pid)) == {"big:70b", "both:7b"}
    assert await record_changes(pair.hub.db) == 1


@pytest.mark.parametrize("expose", p.EXPOSE_MODES)
async def test_refresh_on_the_hub_makes_the_worker_look(
    pair: Pair, expose: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker's own health loop does not run here: all that is new
    comes from the refresh."""
    await pair.connect(expose)
    individual = expose == p.EXPOSE_INDIVIDUAL
    if individual:
        await _wait_for(lambda: pair.child_is("gpu", ProviderStatus.IDLE))
        await _wait_for(lambda: pair.child_is("npu", ProviderStatus.IDLE))
    else:
        await _wait_for(lambda: pair.models(pair.pid))
    pair.gpu.models.append("new:1b")
    pair.npu.up = False

    await pair.hub.pm.refresh_provider(pair.pid)
    if individual:
        gpu, npu = await pair.child("gpu"), await pair.child("npu")
        assert await pair.models(gpu.id) == {
            "big:70b": True,
            "both:7b": True,
            "new:1b": True,
        }
        assert npu.status == ProviderStatus.OFFLINE
        assert set(await pair.models(npu.id)) == {"small:1b", "both:7b"}
        # One provider alone, back up.
        pair.npu.up = True
        assert await pair.hub.pm.refresh_provider(npu.id) == ProviderStatus.IDLE
    else:
        assert await pair.models(pair.pid) == {
            "big:70b": True,
            "both:7b": True,
            "new:1b": True,
            "small:1b": False,
        }


async def test_a_group_with_every_member_down_is_offline_not_gone(pair: Pair) -> None:
    group = await pair.worker.db.create_model_group("smart")
    assert group.id is not None
    await pair.worker.db.add_model_group_member(group.id, "big:70b")
    await pair.connect(p.EXPOSE_COMBINED)

    async def group_is(up: bool) -> bool:
        return (await pair.models(pair.pid)).get("smart") is up

    await _wait_for(lambda: group_is(True))
    pair.gpu.up = False
    await _worker_check(pair)
    await _wait_for(lambda: group_is(False))


async def test_offline_models_are_told_to_hubs_only(pair: Pair) -> None:
    pair.gpu.up = False
    await _worker_check(pair)
    from llama_router.worker_link.relay import RELAY_HEADER, relay_token

    via = {p.HUB_HEADER: p.HUB_HEADER_VALUE, RELAY_HEADER: relay_token()}
    base = f"http://127.0.0.1:{settings.api_port}"
    async with httpx.AsyncClient(base_url=base) as c:
        assert "offline_models" not in (await c.get("/api/tags")).json()
        assert "offline_models" not in (await c.get("/v1/models")).json()
        tags = (await c.get("/api/tags", headers=via)).json()
        models = (await c.get("/v1/models", headers=via)).json()
        assert [m["name"] for m in tags["offline_models"]] == ["big:70b"]
        assert models["offline_models"] == [{"id": "big:70b"}]
        # A provider kept from the hub stays unknown to it, up or down.
        await pair.worker.db.set_hub_shared_providers([pair.npu_id])
        tags = (await c.get("/api/tags", headers=via)).json()
        assert tags["offline_models"] == []


async def test_older_workers_are_not_asked_to_refresh() -> None:
    sent: list[str] = []

    class Socket:
        async def send_text(self, data: str) -> None:
            sent.append(data)

    def conn(*features: str) -> WorkerConnection:
        return WorkerConnection(
            Socket(),  # type: ignore[arg-type]
            worker_id=1,
            name="w",
            provider_id=1,
            protocols=["ollama"],
            max_concurrency=1,
            software_version=None,
            remote_addr=None,
            features=features,
        )

    assert not await conn().refresh()
    assert sent == []


async def test_refresh_gives_up_on_a_silent_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub_mod, "_REFRESH_TIMEOUT", 0.01)

    class Socket:
        async def send_text(self, data: str) -> None:
            pass

    conn = WorkerConnection(
        Socket(),  # type: ignore[arg-type]
        worker_id=1,
        name="w",
        provider_id=1,
        protocols=["ollama"],
        max_concurrency=1,
        software_version=None,
        remote_addr=None,
        features=[p.FEATURE_REFRESH],
    )
    assert not await conn.refresh(3)
    assert conn._refreshes == {}


async def test_offline_models_are_left_out_of_routing_but_shown(
    dash_client: tuple[httpx.AsyncClient, Database],
) -> None:
    client, db = dash_client
    pm = dash_deps.get_pm()
    box = await pm.add_worker_provider("box")
    pid = box.require_id()
    child = await db.add_provider(
        "box/gpu", worker_name="box/7", worker_parent_id=pid, worker_remote_id=7
    )
    await db.update_provider_status(pid, ProviderStatus.IDLE)
    await db.set_provider_models(
        pid,
        [
            ProviderModel(provider_id=pid, name="up"),
            ProviderModel(provider_id=pid, name="down", details={MODEL_OFFLINE: True}),
        ],
    )
    rt = Router(db, pm)
    prefs = RoutingPreferences()
    assert await rt.route("up", CHAT, prefs) is not None
    assert await rt.route("down", CHAT, prefs) is None
    assert [m["name"] for m in await db.list_all_models()] == ["up"]
    assert await db.get_providers_for_model("down") == []
    assert len(await db.get_providers_for_model("up")) == 1

    page = (await client.get(f"/providers/{pid}")).text
    assert "Its provider is offline on the worker" in page
    assert "Providers it shares (1)" in page
    assert f"/providers/{child.id}" in page
    assert "down (offline)" in (await client.get("/")).text
