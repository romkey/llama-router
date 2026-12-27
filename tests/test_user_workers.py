"""Workers a dashboard user registers: theirs alone until shared and approved."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command

from llama_router.catalog_digest import record_changes
from llama_router.config import settings
from llama_router.dashboard import deps as dash_deps
from llama_router.dashboard.app import app as dashboard_app
from llama_router.dashboard.auth_core import hash_password
from llama_router.dashboard.middleware import invalidate_dashboard_user_count_cache
from llama_router.database import Database
from llama_router.db_migrate import run_upgrade_sync
from llama_router.model_listing import listed_models
from llama_router.models import (
    SHARING_APPROVED,
    SHARING_DECLINED,
    SHARING_PRIVATE,
    SHARING_REQUESTED,
    ProviderModel,
    ProviderStatus,
)
from llama_router.outages import Failure
from llama_router.provider_manager import ProviderManager
from llama_router.router import Router
from llama_router.worker_notices import WorkerNotices
from tests.test_audit import _routes
from tests.test_db_migrate import _alembic_cfg
from tests.test_user_model_groups import (
    CHAT,
    DashClient,
    _as,
    _people,
    _prefs,
    _provider,
)

PRIVATE_MODEL = "ann-secret-model"


async def _admin(db: Database, email: str | None = None) -> int:
    uid = await db.create_dashboard_user("root", hash_password("pw-123456789"), True)
    if email:
        await db._execute(
            "UPDATE dashboard_users SET email = ? WHERE id = ?", (email, uid)
        )
    invalidate_dashboard_user_count_cache()
    return uid


async def _worker(
    db: Database,
    pm: ProviderManager,
    owner: int,
    name: str = "ann/box",
    models: tuple[str, ...] = (PRIVATE_MODEL,),
    sharing: str = SHARING_PRIVATE,
) -> tuple[int, int]:
    """A registered worker with models, as (worker id, provider id)."""
    p = await pm.add_worker_provider(
        name, private_to_user_id=None if sharing == SHARING_APPROVED else owner
    )
    pid = p.require_id()
    wid = await db.create_worker(
        name,
        f"hash-{name}",
        "lrw_x",
        pid,
        None,
        owner_user_id=owner,
        sharing=sharing,
        notify_admins=True,
    )
    await db.update_provider_status(pid, ProviderStatus.IDLE)
    await db.set_provider_models(
        pid, [ProviderModel(provider_id=pid, name=m) for m in models]
    )
    return wid, pid


async def _state(db: Database, wid: int) -> str:
    worker = await db.get_worker(wid)
    assert worker is not None
    return str(worker["sharing"])


async def _set(
    db: Database, pm: ProviderManager, wid: int, sharing: str, *expected: str
) -> bool:
    worker = await db.get_worker(wid)
    assert worker is not None
    return await pm.set_worker_sharing(worker, sharing, expected=expected)


# --- Routing ---


@pytest.mark.parametrize("mode", ["balanced", "latency", "throughput", "cheapest"])
async def test_only_the_owner_is_routed_to_a_private_worker(
    db: Database, pm: ProviderManager, mode: str
) -> None:
    ann, bob = await _people(db)
    public = await _provider(db, "a", {"qwen": 900.0})
    _, pid = await _worker(db, pm, ann, models=("qwen", PRIVATE_MODEL))
    rt = Router(db, pm)

    got = await rt.route(PRIVATE_MODEL, CHAT, _prefs(ann, mode=mode))
    assert got is not None
    assert got.provider.id == pid
    for other in (_prefs(bob, mode=mode), _prefs(None, mode=mode)):
        assert await rt.route(PRIVATE_MODEL, CHAT, other) is None
        # A model both serve only ever goes to the public provider.
        for _ in range(10):
            both = await rt.route("qwen", CHAT, other)
            assert both is not None
            assert both.provider.id == public.id
    assert await rt.route(PRIVATE_MODEL, CHAT, None) is None


async def test_chaos_only_picks_from_what_the_user_may_use(
    db: Database, pm: ProviderManager
) -> None:
    ann, bob = await _people(db)
    public = await _provider(db, "a", {"qwen": 900.0})
    _, pid = await _worker(db, pm, ann)
    rt = Router(db, pm)

    async def picked(owner: int | None) -> set[int | None]:
        got = [
            await rt.route("qwen", CHAT, _prefs(owner, mode="chaos")) for _ in range(60)
        ]
        return {r.provider.id for r in got if r is not None}

    assert await picked(ann) == {public.id, pid}
    assert await picked(bob) == {public.id}
    assert await picked(None) == {public.id}


async def test_pins_groups_and_fallbacks_do_not_reach_a_private_worker(
    db: Database, pm: ProviderManager
) -> None:
    ann, bob = await _people(db)
    _, pid = await _worker(db, pm, ann)
    # Ann shares a group whose member is her private model; bob opts in.
    group = await db.create_user_model_group(
        ann, "hers", members=[(PRIVATE_MODEL, pid)], shared=True
    )
    assert group.id is not None
    await db.subscribe_user_model_group(bob, group.id)
    await db.create_user_model_group(bob, "guess", members=[(PRIVATE_MODEL, pid)])
    await db.set_model_fallback("absent", PRIVATE_MODEL)
    rt = Router(db, pm)

    assert await rt.route("hers", CHAT, _prefs(ann)) is not None
    for name in ("hers", "guess", "absent"):
        assert await rt.route(name, CHAT, _prefs(bob)) is None, name
    only = _prefs(bob, allowed_providers=frozenset({pid}))
    assert await rt.route(PRIVATE_MODEL, CHAT, only) is None


async def test_a_hub_never_gets_a_users_private_worker(
    db: Database, pm: ProviderManager
) -> None:
    ann, _ = await _people(db)
    await _worker(db, pm, ann)
    rt = Router(db, pm)
    assert await rt.route(PRIVATE_MODEL, CHAT, _prefs(ann, hub_only=True)) is None
    assert pm.hub_offers(await db.list_providers()) == []


async def test_explain_does_not_name_a_private_worker(
    db: Database, pm: ProviderManager
) -> None:
    ann, bob = await _people(db)
    await _worker(db, pm, ann)
    rt = Router(db, pm)
    mine = await rt.explain(PRIVATE_MODEL, CHAT, _prefs(ann))
    theirs = await rt.explain(PRIVATE_MODEL, CHAT, _prefs(bob))
    assert "ann/box" in str(mine)
    assert "ann/box" not in str(theirs)


async def test_listed_models(db: Database, pm: ProviderManager) -> None:
    ann, bob = await _people(db)
    await _provider(db, "a", {"qwen": 1.0})
    await _worker(db, pm, ann)
    for user, want in (
        (ann, {"qwen", PRIVATE_MODEL}),
        (bob, {"qwen"}),
        (None, {"qwen"}),
    ):
        rows = await db.list_all_models(user_id=user)
        assert {m["name"] for m in rows} == want
        listed = await listed_models(db, None, owner_user_id=user)
        assert {m["name"] for m in listed} == want


# --- Sharing ---


async def test_sharing_changes_who_is_routed(db: Database, pm: ProviderManager) -> None:
    ann, bob = await _people(db)
    wid, pid = await _worker(db, pm, ann)
    child = await db.add_provider(
        "ann/box/gpu",
        worker_name="ann/box/1",
        worker_parent_id=pid,
        worker_remote_id=1,
        private_to_user_id=ann,
    )
    rt = Router(db, pm)

    async def visible() -> set[bool]:
        rows = [await db.get_provider(i) for i in (pid, child.require_id())]
        await rt.rebuild()
        routed = await rt.route(PRIVATE_MODEL, CHAT, _prefs(bob)) is not None
        return {p is not None and p.visible_to(bob) for p in rows} | {routed}

    assert await visible() == {False}
    # Nothing to approve yet.
    assert not await _set(db, pm, wid, SHARING_APPROVED, SHARING_REQUESTED)
    assert await _set(db, pm, wid, SHARING_REQUESTED, SHARING_PRIVATE)
    assert await visible() == {False}
    assert await _set(db, pm, wid, SHARING_APPROVED, SHARING_REQUESTED)
    assert await visible() == {True}
    assert await _set(db, pm, wid, SHARING_PRIVATE, SHARING_APPROVED)
    assert await visible() == {False}


async def test_a_workers_new_providers_are_private_too(
    db: Database, pm: ProviderManager
) -> None:
    ann, _ = await _people(db)
    _, pid = await _worker(db, pm, ann)
    entry = {"id": 1, "name": "gpu", "locality": "local"}
    parent = await db.get_provider(pid)
    assert parent is not None
    child = await pm._sync_child(parent, None, entry, "ann/box/gpu")
    assert child is not None
    assert child.private_to_user_id == ann


async def test_changes_leave_out_a_worker_until_it_is_approved(
    db: Database, pm: ProviderManager
) -> None:
    ann, _ = await _people(db)
    await db.add_provider("public")
    await record_changes(db)
    wid, _ = await _worker(db, pm, ann)
    assert await record_changes(db) == 0
    await _set(db, pm, wid, SHARING_REQUESTED, SHARING_PRIVATE)
    assert await record_changes(db) == 0
    await _set(db, pm, wid, SHARING_APPROVED, SHARING_REQUESTED)
    assert await record_changes(db) > 0
    assert "ann/box" in str(await db.get_catalog_snapshot())


# --- The dashboard ---


@pytest.fixture
async def hub(dash_client: DashClient) -> tuple[httpx.AsyncClient, Database, Any]:
    c, db = dash_client
    pm = ProviderManager(db)
    pm.attach_router(Router(db, pm))
    dash_deps.init(db, pm)
    return c, db, pm


async def test_register_offer_approve_withdraw(hub: Any) -> None:
    c, db, _ = hub
    ann, bob = await _people(db)
    root = await _admin(db)
    made = await c.post("/api/my-workers", headers=_as(ann), json={"name": "Box"})
    assert made.status_code == 201, made.text
    wid, pid = made.json()["id"], made.json()["provider_id"]
    assert made.json()["name"] == "ann/box"
    assert made.json()["token"] in made.json()["env_example"]
    provider = await db.get_provider(pid)
    assert provider.private_to_user_id == ann

    # Only the owner's own list has it, and only the owner may change it.
    mine = (await c.get("/api/my-workers", headers=_as(ann))).json()["workers"]
    assert [(w["id"], w["sharing"]) for w in mine] == [(wid, "private")]
    for user in (bob, root):
        rows = (await c.get("/api/my-workers", headers=_as(user))).json()["workers"]
        assert rows == []
        for method, path in (
            ("POST", "/rotate"),
            ("POST", "/sharing"),
            ("DELETE", ""),
        ):
            r = await c.request(
                method,
                f"/api/my-workers/{wid}{path}",
                headers=_as(user),
                json={"shared": True},
            )
            assert r.status_code == 404

    # An admin cannot share it before it is offered; a user can't approve.
    approve = f"/api/workers/{wid}/sharing"
    r = await c.post(approve, headers=_as(root), json={"approve": True})
    assert r.status_code == 409
    share = f"/api/my-workers/{wid}/sharing"
    r = await c.post(share, headers=_as(ann), json={"shared": True})
    assert r.json()["sharing"] == SHARING_REQUESTED
    r = await c.post(approve, headers=_as(ann), json={"approve": True})
    assert r.status_code == 403
    assert not (await db.get_provider(pid)).visible_to(bob)

    page = (await c.get("/", headers=_as(root))).text
    assert "waiting for your approval" in page
    assert "private: ann" in page
    r = await c.post(approve, headers=_as(root), json={"approve": True})
    assert r.json()["sharing"] == SHARING_APPROVED
    assert (await db.get_provider(pid)).visible_to(bob)
    # Offering again changes nothing: it must not go back to waiting.
    r = await c.post(share, headers=_as(ann), json={"shared": True})
    assert r.json()["sharing"] == SHARING_APPROVED

    # Taking it back is immediate, and drops the approval.
    r = await c.post(share, headers=_as(ann), json={"shared": False})
    assert r.json()["sharing"] == SHARING_PRIVATE
    assert not (await db.get_provider(pid)).visible_to(bob)
    r = await c.post(share, headers=_as(ann), json={"shared": True})
    assert r.json()["sharing"] == SHARING_REQUESTED

    r = await c.post(approve, headers=_as(root), json={"approve": False})
    assert await _state(db, wid) == SHARING_DECLINED
    actions = [e["action"] for e in await db.list_audit_log()]
    assert {"my_worker.create", "my_worker.sharing", "worker.sharing"} <= set(actions)

    r = await c.delete(f"/api/my-workers/{wid}", headers=_as(ann))
    assert r.status_code == 200
    assert await db.get_provider(pid) is None


async def test_admin_added_workers_stay_public(hub: Any) -> None:
    c, db, _ = hub
    root = await _admin(db)
    made = (await c.post("/api/workers", headers=_as(root), json={"name": "x1"})).json()
    assert (await db.get_provider(made["provider_id"])).visible_to(None)
    assert await db.list_worker_notices() == []
    r = await c.post(
        f"/api/workers/{made['id']}/sharing", headers=_as(root), json={"approve": False}
    )
    assert r.status_code == 409
    assert (await db.get_provider(made["provider_id"])).visible_to(None)


async def test_withdrawing_an_offer_keeps_the_registration_notice(hub: Any) -> None:
    c, db, _ = hub
    ann, _ = await _people(db)
    root = await _admin(db)
    body = {"name": "box", "shared": True}
    wid = (await c.post("/api/my-workers", headers=_as(ann), json=body)).json()["id"]
    share = f"/api/my-workers/{wid}/sharing"
    await c.post(share, headers=_as(ann), json={"shared": False})
    assert [w["id"] for w in await db.list_worker_notices()] == [wid]
    # Once the registration was emailed, a withdrawn offer leaves no news.
    await db.clear_worker_notice(wid, SHARING_PRIVATE)
    await c.post(share, headers=_as(ann), json={"shared": True})
    assert [w["id"] for w in await db.list_worker_notices()] == [wid]
    await c.post(share, headers=_as(ann), json={"shared": False})
    assert await db.list_worker_notices() == []
    # An administrator who decides on an offer knows about the worker.
    await c.post(share, headers=_as(ann), json={"shared": True})
    decide = f"/api/workers/{wid}/sharing"
    await c.post(decide, headers=_as(root), json={"approve": False})
    assert await db.list_worker_notices() == []


async def test_an_admins_own_offer_needs_no_approval(hub: Any) -> None:
    c, db, _ = hub
    root = await _admin(db)
    r = await c.post(
        "/api/my-workers", headers=_as(root), json={"name": "box", "shared": True}
    )
    assert r.json()["sharing"] == SHARING_APPROVED
    assert (await db.get_provider(r.json()["provider_id"])).visible_to(None)
    assert await db.list_worker_notices() == []


async def test_registration_is_checked(
    hub: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    c, db, _ = hub
    ann, bob = await _people(db)
    monkeypatch.setattr(settings, "max_workers_per_user", 1)

    async def add(user: int, **body: object) -> int:
        r = await c.post("/api/my-workers", headers=_as(user), json=body)
        return int(r.status_code)

    assert await add(ann, name="") == 400
    assert await add(ann, name="a/b") == 400
    assert await add(ann, name="x" * 64) == 400
    assert await add(ann, name="box", shared="yes") == 400
    assert await add(ann, name="box", expires_in_days=-1) == 400
    assert await db.list_providers() == []
    assert await add(ann, name="box") == 201
    assert await add(ann, name="box2") == 409
    # Another user may use the same name.
    assert await add(bob, name="box") == 201


async def test_other_users_see_nothing_of_a_private_worker(hub: Any) -> None:
    c, db, pm = hub
    ann, bob = await _people(db)
    root = await _admin(db)
    _, pid = await _worker(db, pm, ann)
    await pm.router.rebuild()
    pm.stats.outages.failed(
        pid, PRIVATE_MODEL, "chat", Failure("model", "timeout"), local=True
    )
    assert PRIVATE_MODEL in str(pm.stats.outages.active())
    # Every page and API of the dashboard, so a new one is covered too.
    paths = {
        r.path
        for r in _routes(dashboard_app.router.routes)
        if "GET" in (getattr(r, "methods", None) or ())
    }
    # A provider's or model's pages, tried with this one's.
    paths = {
        p.replace("{provider_id}", str(pid)).replace("{model_name:path}", PRIVATE_MODEL)
        for p in paths
    }
    assert {"/", "/chat", "/changes", "/api/status"} <= paths
    leaks = []
    for path in sorted(paths):
        r = await c.get(path, headers=_as(bob))
        if r.status_code == 200 and ("ann/box" in r.text or PRIVATE_MODEL in r.text):
            leaks.append(path)
    assert leaks == []
    for path in (f"/providers/{pid}", f"/api/providers/{pid}/prices"):
        assert (await c.get(path, headers=_as(bob))).status_code == 404
        assert (await c.get(path, headers=_as(ann))).status_code == 200
        assert (await c.get(path, headers=_as(root))).status_code == 200
    for path in ("/", "/api/status", "/api/chat/targets", "/api/my-groups"):
        assert "ann/box" in (await c.get(path, headers=_as(ann))).text, path
    # Signed out: neither named nor counted.
    health = await c.get("/health")
    assert health.json()["providers"] == 0


async def test_other_users_cannot_name_a_private_provider(hub: Any) -> None:
    c, db, pm = hub
    ann, bob = await _people(db)
    _, pid = await _worker(db, pm, ann)
    member = {"name": "g", "members": [{"model_name": "m", "provider_id": pid}]}
    key = {"label": "k", "allowed_providers": [pid]}
    for path, body in (("/api/my-groups", member), ("/api/my-keys", key)):
        assert (await c.post(path, headers=_as(bob), json=body)).status_code >= 400
        r = await c.post(path, headers=_as(ann), json=body)
        assert r.status_code < 300, r.text


async def test_removing_or_unapproving_a_user_covers_their_workers(hub: Any) -> None:
    c, db, pm = hub
    ann, bob = await _people(db)
    root = await _admin(db)
    _, pid = await _worker(db, pm, ann)
    wid, _ = await _worker(db, pm, bob, "bob/box", sharing=SHARING_APPROVED)
    assert (await c.post(f"/users/{ann}/delete", headers=_as(root))).status_code == 303
    assert await db.get_provider(pid) is None
    await c.post(f"/users/{bob}/unapprove", headers=_as(root))
    assert not (await db.get_worker(wid))["enabled"]


# --- Email to administrators ---


class Outbox:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.failing: set[str] = set()

    async def __call__(self, to: str, subject: str, body: str) -> None:
        if to in self.failing:
            raise OSError("down")
        self.sent.append((to, subject, body))


async def test_admins_are_emailed_once(
    db: Database, pm: ProviderManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "dashboard_url", "https://hub.test/")
    ann, _ = await _people(db)
    wid, _ = await _worker(db, pm, ann)
    notices, outbox, now = WorkerNotices(db), Outbox(), [0.0]
    notices.send, notices.clock = outbox, lambda: now[0]

    # Kept until there is a mail server, and an administrator to tell.
    assert await notices.send_pending() == 0
    monkeypatch.setattr(settings, "smtp_host", "mail.test")
    assert await notices.send_pending() == 0
    await _admin(db, "root@example.org")
    outbox.failing = {"root@example.org"}
    assert await notices.send_pending() == 0
    outbox.failing = set()
    assert await notices.send_pending() == 0  # backing off
    now[0] = 3600.0
    assert await notices.send_pending() == 1
    assert await notices.send_pending() == 0
    ((to, subject, body),) = outbox.sent
    assert (to, subject) == ("root@example.org", "llama-router: 1 new worker")
    assert "ann/box (from ann)" in body
    assert "https://hub.test/?tab=workers" in body

    # Offering it is news again.
    worker = await db.get_worker(wid)
    assert worker is not None
    await pm.set_worker_sharing(worker, SHARING_REQUESTED, expected=(SHARING_PRIVATE,))
    # Told about it as it was before: the offer is still news.
    await db.clear_worker_notice(wid, SHARING_PRIVATE)
    assert await notices.send_pending() == 1
    assert "waiting for approval" in outbox.sent[-1][1]
    assert await notices.send_pending() == 0


# --- Migration ---


def test_downgrade_removes_private_workers_only(tmp_path: Path) -> None:
    dbfile = tmp_path / "db.sqlite"
    url = f"sqlite:///{dbfile}"
    run_upgrade_sync(url)
    con = sqlite3.connect(dbfile)
    con.executescript(
        """
        INSERT INTO providers (id, name, private_to_user_id)
            VALUES (1, 'public', NULL), (2, 'ann/box', 7), (3, 'bob/box', NULL);
        INSERT INTO workers (name, token_hash, token_prefix, provider_id,
                             owner_user_id, sharing)
            VALUES ('public', 'a', 'a', 1, NULL, 'private'),
                   ('ann/box', 'b', 'b', 2, 7, 'requested'),
                   ('bob/box', 'c', 'c', 3, 8, 'approved');
        """
    )
    con.close()
    command.downgrade(_alembic_cfg(url), "042_catalog_changes")
    con = sqlite3.connect(dbfile)
    left = [
        [r[0] for r in con.execute(f"SELECT name FROM {t} ORDER BY id")]  # noqa: S608
        for t in ("providers", "workers")
    ]
    con.close()
    assert left == [["public", "bob/box"]] * 2
    run_upgrade_sync(url)
