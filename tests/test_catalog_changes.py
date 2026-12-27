"""Recording provider and model changes, the Changes page and the digests."""

from __future__ import annotations

import contextlib
import smtplib
import sqlite3
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from email.message import EmailMessage
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from pydantic import ValidationError

from llama_router import mailer
from llama_router.catalog_changes import (
    CatalogChange,
    Snapshot,
    diff,
    headline,
    range_label,
    summarize,
)
from llama_router.catalog_digest import (
    MAX_LISTED,
    CatalogDigest,
    due_through,
    email_body,
    record_changes,
)
from llama_router.config import Settings, settings
from llama_router.dashboard.auth_core import AUTH_COOKIE, hash_password, sign_session
from llama_router.dashboard.middleware import invalidate_dashboard_user_count_cache
from llama_router.database import Database
from llama_router.models import ProviderModel
from llama_router.provider_manager import ProviderManager
from llama_router.provider_secrets import session_signing_key
from tests.test_alembic_roundtrip import _cfg

DashClient = tuple[httpx.AsyncClient, Database]


@pytest.fixture(autouse=True)
def _zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A server five hours behind UTC, so mixing up zones shows."""
    monkeypatch.setenv("TZ", "EST5")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _local(day: int, hour: int = 12) -> datetime:
    """A time in December 2026 on the server's clock; the 21st is a Monday."""
    return datetime(2026, 12, day, hour, tzinfo=UTC) + timedelta(hours=5)


def _snap(**providers: list[str]) -> Snapshot:
    return {
        name: {"name": name, "models": models} for name, models in providers.items()
    }


async def _set_models(db: Database, provider_id: int | None, *names: str) -> None:
    assert provider_id is not None
    await db.set_provider_models(
        provider_id, [ProviderModel(provider_id=provider_id, name=n) for n in names]
    )


# --- comparing and summing up ---


def test_diff_and_summary() -> None:
    old = _snap(gone=["a", "b"], kept=["a", "b"], same=["x"])
    new = _snap(new=["z"], kept=["b", "c"], same=["x"])
    summary = summarize(diff(old, new))
    assert [(p.name, p.status, p.models_added, p.models_removed) for p in summary] == [
        ("gone", "removed", [], ["a", "b"]),
        ("kept", "", ["c"], ["a"]),
        ("new", "added", ["z"], []),
    ]
    assert headline(summary) == (
        "1 provider added, 1 provider removed, 2 models added, 3 models removed"
    )
    assert headline([]) == "no changes"


@pytest.mark.parametrize(
    "steps",
    [
        [_snap(p=["a"]), _snap(p=[]), _snap(p=["a"])],
        [_snap(), _snap(p=["a"]), _snap()],
        [_snap(p=["a"]), _snap(), _snap(p=["a"])],
        [
            {"1": {"name": "a", "models": []}},
            {"1": {"name": "b", "models": []}},
            {"1": {"name": "a", "models": []}},
        ],
        # Deleted and added again between two checks: another identity.
        [{"1": {"name": "p", "models": ["a"]}}, {"2": {"name": "p", "models": ["a"]}}],
    ],
)
def test_what_is_undone_within_a_period_is_not_mentioned(steps: list[Snapshot]) -> None:
    changes: list[CatalogChange] = []
    for before, after in pairwise(steps):
        changes += diff(before, after)
    assert changes
    assert summarize(changes) == []


def test_rename_carries_earlier_changes_along() -> None:
    a: Snapshot = {"1": {"name": "old", "models": []}}
    b: Snapshot = {"1": {"name": "old", "models": ["m"]}}
    c: Snapshot = {"1": {"name": "new", "models": ["m"]}}
    (p,) = summarize(diff(a, b) + diff(b, c))
    assert (p.name, p.previous_name, p.models_added) == ("new", "old", ["m"])
    # New in this period: nobody knew it under the old name.
    (p,) = summarize(diff({}, b) + diff(b, c))
    assert (p.name, p.status, p.previous_name) == ("new", "added", None)


def _named(**names: str) -> Snapshot:
    """Providers by identity, each with one model called after it."""
    return {key: {"name": name, "models": [f"m-{key}"]} for key, name in names.items()}


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        # A freed name taken by another provider, at once and later.
        (
            [_named(x="a", y="b"), _named(x="b")],
            [("b", "", "a"), ("b", "removed", None)],
        ),
        (
            [_named(x="a", y="b"), _named(x="a"), _named(x="b")],
            [("b", "", "a"), ("b", "removed", None)],
        ),
        (
            [_named(x="a", y="b"), _named(x="b", y="c")],
            [("b", "", "a"), ("c", "", "b")],
        ),
        ([_named(x="a"), _named(x="b", y="a")], [("a", "added", None), ("b", "", "a")]),
        # Swapped between two checks.
        (
            [_named(x="a", y="b"), _named(x="b", y="a")],
            [("a", "", "b"), ("b", "", "a")],
        ),
    ],
)
def test_reused_names_hide_nothing(
    steps: list[Snapshot], expected: list[tuple[str, str, str | None]]
) -> None:
    changes: list[CatalogChange] = []
    for before, after in pairwise(steps):
        changes += diff(before, after)
    summary = summarize(changes)
    assert [(p.name, p.status, p.previous_name) for p in summary] == expected
    # Models are listed only for providers that came or went.
    assert all(
        bool(p.models_added or p.models_removed) == bool(p.status) for p in summary
    )


def test_labels() -> None:
    day = date(2026, 12, 21)
    assert range_label(day, day + timedelta(days=1)) == "Monday, 21 December 2026"
    assert range_label(day, day + timedelta(days=7)) == (
        "21 December 2026 to 27 December 2026"
    )


# --- recording ---


async def test_records_changes_after_a_baseline(db: Database) -> None:
    p = await db.add_provider("box")
    await _set_models(db, p.id, "a")
    assert await record_changes(db) == 0  # what was there is not news
    assert await record_changes(db) == 0
    await _set_models(db, p.id, "b")
    q = await db.add_provider("cloud")
    assert await record_changes(db, now=_local(22)) == 3
    assert q.id is not None
    await db.remove_provider(q.id)
    assert await record_changes(db, now=_local(23)) == 1
    changes = await db.list_catalog_changes(_local(22, 0), _local(23, 0))
    assert {(c.kind, c.provider, c.model) for c in changes} == {
        ("model_removed", "box", "a"),
        ("model_added", "box", "b"),
        ("provider_added", "cloud", None),
    }


async def test_offline_provider_is_not_a_change(db: Database) -> None:
    from llama_router.models import ProviderStatus

    p = await db.add_provider("box")
    await _set_models(db, p.id, "a")
    await record_changes(db)
    assert p.id is not None
    await db.update_provider_status(p.id, ProviderStatus.OFFLINE)
    assert await record_changes(db) == 0


async def test_retention(db: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    await record_changes(db)
    await db.add_provider("old")
    await record_changes(db, now=datetime.now(UTC) - timedelta(days=400))
    await db.add_provider("recent")
    await record_changes(db)
    monkeypatch.setattr(settings, "request_log_retention_days", 0)
    monkeypatch.setattr(settings, "audit_retention_days", 0)
    await ProviderManager(db).purge_request_logs(force=True)
    left = await db.list_catalog_changes(
        datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC)
    )
    assert [c.provider for c in left] == ["recent"]


# --- digests ---


class Outbox:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.error: Exception | None = None

    async def __call__(self, to: str, subject: str, body: str) -> None:
        if self.error is not None:
            raise self.error
        self.sent.append((to, subject, body))


@pytest.fixture
def outbox(monkeypatch: pytest.MonkeyPatch) -> Outbox:
    monkeypatch.setattr(settings, "smtp_host", "mail.test")
    monkeypatch.setattr(settings, "digest_hour", 8)
    return Outbox()


def _digest(db: Database, outbox: Outbox) -> CatalogDigest:
    digest = CatalogDigest(db)
    digest.send = outbox
    return digest


async def _subscriber(
    db: Database, frequency: str, start: datetime, name: str = "ann"
) -> int:
    uid = await db.create_dashboard_user(name, hash_password("pw-123456789"), False)
    await db.set_digest_preferences(uid, frequency, f"{name}@example.org", start=start)
    return uid


def test_due_through_waits_for_the_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "digest_hour", 8)
    assert due_through("daily", _local(22, 7)) == _local(21, 0)
    assert due_through("daily", _local(22, 8)) == _local(22, 0)
    assert due_through("weekly", _local(21, 7)) == _local(14, 0)
    assert due_through("weekly", _local(21, 8)) == _local(21, 0)
    assert due_through("weekly", _local(27, 23)) == _local(21, 0)


async def test_daily_digest_once_a_day(db: Database, outbox: Outbox) -> None:
    await record_changes(db)
    await _subscriber(db, "daily", _local(21, 0))
    digest = _digest(db, outbox)
    await db.add_provider("box")
    await record_changes(db, now=_local(21, 23))
    await db.add_provider("later")
    await record_changes(db, now=_local(22, 1))
    assert await digest.send_due(now=_local(22, 7)) == 0
    assert await digest.send_due(now=_local(22, 8)) == 1
    assert await digest.send_due(now=_local(22, 9)) == 0
    ((to, subject, body),) = outbox.sent
    assert (to, subject) == ("ann@example.org", "llama-router: 1 provider added")
    assert "Monday, 21 December 2026" in body
    assert "box (added)" in body
    assert "later" not in body
    # Off for two days: the next digest covers both.
    assert await digest.send_due(now=_local(24, 8)) == 1
    assert "later" in outbox.sent[1][2]
    # Nothing new: no email.
    assert await digest.send_due(now=_local(25, 8)) == 0


async def test_weekly_digest_goes_out_on_monday(db: Database, outbox: Outbox) -> None:
    await record_changes(db)
    await _subscriber(db, "weekly", _local(15, 0))
    await db.add_provider("box")
    await record_changes(db, now=_local(16))
    digest = _digest(db, outbox)
    assert await digest.send_due(now=_local(20, 23)) == 0
    assert await digest.send_due(now=_local(21, 8)) == 1
    assert "15 December 2026 to 20 December 2026" in outbox.sent[0][2]


async def test_failed_digest_is_retried_later(db: Database, outbox: Outbox) -> None:
    await record_changes(db)
    await _subscriber(db, "daily", _local(21, 0))
    await db.add_provider("box")
    await record_changes(db, now=_local(21))
    digest = _digest(db, outbox)
    now = [0.0]
    digest.clock = lambda: now[0]
    outbox.error = smtplib.SMTPAuthenticationError(535, b"no")
    assert await digest.send_due(now=_local(22, 9)) == 0
    outbox.error = None
    assert await digest.send_due(now=_local(22, 9)) == 0  # too soon
    now[0] = 3600.0
    assert await digest.send_due(now=_local(22, 10)) == 1


async def test_who_gets_no_digest(
    db: Database, outbox: Outbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    await record_changes(db)
    await _subscriber(db, "none", _local(21, 0), "off")
    waiting = await _subscriber(db, "daily", _local(21, 0), "waiting")
    await db.unapprove_dashboard_user(waiting)
    ann = await _subscriber(db, "daily", _local(21, 0))
    await db.add_provider("box")
    await record_changes(db, now=_local(21))
    digest = _digest(db, outbox)
    with monkeypatch.context() as m:
        m.setattr(settings, "smtp_host", "")
        assert await digest.send_due(now=_local(22)) == 0
    assert await digest.send_due(now=_local(22)) == 1
    assert [to for to, _, _ in outbox.sent] == ["ann@example.org"]
    # Changing the frequency keeps the mark; turning it back on moves it.
    await db.set_digest_preferences(ann, "weekly", None, start=_local(24, 0))
    await db.set_digest_preferences(ann, "daily", "a@b.c", start=_local(24, 0))
    (sub,) = await db.list_digest_subscribers()
    assert sub["sent_through"] == _local(22, 0)
    await db.set_digest_preferences(ann, "none", None, start=_local(24, 0))
    await db.set_digest_preferences(ann, "daily", "a@b.c", start=_local(24, 0))
    (sub,) = await db.list_digest_subscribers()
    assert sub["sent_through"] == _local(24, 0)


def test_email_body(monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"m{i:03}" for i in range(MAX_LISTED + 5)]
    summary = summarize(diff({}, _snap(cloud=names)))
    monkeypatch.setattr(settings, "dashboard_url", "https://llm.example.org/")
    body = email_body(summary, "today")
    assert "+ and 5 more" in body
    assert "https://llm.example.org/changes" in body
    monkeypatch.setattr(settings, "dashboard_url", "")
    assert "http" not in email_body(summary, "today")


async def test_task_starts_and_stops(db: Database) -> None:
    digest = CatalogDigest(db)
    digest.start()
    await digest.stop()
    await digest.stop()


# --- SMTP ---


@pytest.mark.parametrize("security", ["starttls", "tls", "none"])
async def test_mailer(security: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    class Server:
        def __init__(self, host: str, port: int, **kw: Any) -> None:
            calls.append((type(self).__name__, host, port, "context" in kw))

        def __enter__(self) -> Server:
            return self

        def __exit__(self, *_: object) -> None:
            calls.append("quit")

        def starttls(self, *, context: Any) -> None:
            assert context.check_hostname
            calls.append("starttls")

        def login(self, user: str, password: str) -> None:
            calls.append(("login", user, password))

        def send_message(self, msg: EmailMessage) -> None:
            calls.append((msg["From"], msg["To"], msg["Subject"], msg.get_content()))

    class SSLServer(Server):
        pass

    monkeypatch.setattr(smtplib, "SMTP", Server)
    monkeypatch.setattr(smtplib, "SMTP_SSL", SSLServer)
    monkeypatch.setattr(settings, "smtp_host", "mail.test")
    monkeypatch.setattr(settings, "smtp_from", "Router <r@example.org>")
    monkeypatch.setattr(settings, "smtp_username", "u")
    monkeypatch.setattr(settings, "smtp_password", "p")
    monkeypatch.setattr(settings, "smtp_security", security)
    await mailer.send("ann@example.org", "Hi", "Text\n")
    tls = security == "tls"
    expected: list[Any] = [("SSLServer" if tls else "Server", "mail.test", 587, tls)]
    if security == "starttls":
        expected.append("starttls")
    expected += [
        ("login", "u", "p"),
        ("Router <r@example.org>", "ann@example.org", "Hi", "Text\n"),
        "quit",
    ]
    assert calls == expected


def test_smtp_settings_are_checked() -> None:
    with pytest.raises(ValidationError, match="SMTP_FROM"):
        Settings(smtp_host="mail.test")
    assert Settings(smtp_host="mail.test", smtp_from="r@example.org").smtp_port == 587


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("ann@example.org", True),
        ("a.b+c@localhost", True),
        ("ann", False),
        ("a@b.c, d@e.f", False),
        ("a@b.c\nBcc: d@e.f", False),
        ("a@b.c\n", False),
        ("x" * 251 + "@b.c", False),
    ],
)
def test_valid_address(value: str, ok: bool) -> None:
    assert mailer.valid_address(value) is ok


# --- the dashboard ---


def _as(user_id: int, name: str) -> dict[str, str]:
    token = sign_session(user_id, session_signing_key(), username=name)
    return {"Cookie": f"{AUTH_COOKIE}={token}"}


async def _viewer(db: Database) -> tuple[int, dict[str, str]]:
    await db.create_dashboard_user("adm", hash_password("pw-123456789"), True)
    uid = await db.create_dashboard_user("ann", hash_password("pw-123456789"), False)
    invalidate_dashboard_user_count_cache()
    return uid, _as(uid, "ann")


async def test_changes_page_pages_through_updates(dash_client: DashClient) -> None:
    c, db = dash_client
    _, ann = await _viewer(db)
    page = await c.get("/changes", headers=ann)
    assert page.status_code == 200
    assert "No changes" in page.text
    assert "Previous update" not in page.text

    await record_changes(db)
    for day, name in ((1, "first"), (15, "second"), (17, "<third>")):
        await db.add_provider(name)
        await record_changes(db, now=_local(day, 23))
    latest = (await c.get("/api/changes", headers=ann)).json()
    assert latest["start"] == "2026-12-17"
    assert (latest["older"], latest["newer"]) == ("2026-12-15", None)
    middle = (await c.get("/api/changes?start=2026-12-15", headers=ann)).json()
    assert [p["name"] for p in middle["providers"]] == ["second"]
    assert (middle["older"], middle["newer"]) == ("2026-12-01", "2026-12-17")
    week = (await c.get("/api/changes?view=weekly", headers=ann)).json()
    assert (week["start"], week["end"]) == ("2026-12-14", "2026-12-21")
    assert [p["name"] for p in week["providers"]] == ["<third>", "second"]
    assert (week["older"], week["newer"]) == ("2026-11-30", None)

    page = await c.get("/changes?view=weekly", headers=ann)
    assert "&lt;third&gt;" in page.text
    assert 'href="/changes?view=weekly&amp;start=2026-11-30"' in page.text


@pytest.mark.parametrize(
    "query", ["view=hourly", "start=yesterday", "start=9999-12-31", "start=0001-01-01"]
)
async def test_bad_period_is_refused(dash_client: DashClient, query: str) -> None:
    c, _ = dash_client
    resp = await c.get(f"/api/changes?{query}")
    assert resp.status_code == 400


async def test_user_chooses_a_digest(dash_client: DashClient) -> None:
    c, db = dash_client
    uid, ann = await _viewer(db)

    async def save(**body: Any) -> int:
        return (await c.post("/account/digest", json=body, headers=ann)).status_code

    assert await save(frequency="hourly") == 400
    assert await save(frequency="daily") == 400  # nowhere to send it
    assert await save(frequency="daily", email="a@b.c\nBcc: x@y.z") == 400
    assert await save(frequency="daily", email=5) == 400
    assert await save(frequency="weekly", email=" ann@example.org ") == 200
    (sub,) = await db.list_digest_subscribers()
    assert (sub["id"], sub["frequency"], sub["address"]) == (
        uid,
        "weekly",
        "ann@example.org",
    )
    page = (await c.get("/account/security", headers=ann)).text
    assert '<option value="weekly" selected>' in page
    assert "ann@example.org" in page
    assert "Email is not set up" in page
    # The Changes page opens on the period the emails cover.
    assert (await c.get("/api/changes", headers=ann)).json()["view"] == "weekly"
    assert await save(frequency="none") == 200
    assert await db.list_digest_subscribers() == []


async def test_sso_address_is_followed_unless_replaced(dash_client: DashClient) -> None:
    c, db = dash_client
    await db.create_dashboard_user("adm", hash_password("pw-123456789"), True)
    uid = await db.create_oidc_dashboard_user(
        "bo", "iss", "sub", email="bo@old.org", display_name=None, is_admin=False
    )
    invalidate_dashboard_user_count_cache()
    assert (
        "bo@old.org" in (await c.get("/account/security", headers=_as(uid, "bo"))).text
    )
    body = {"frequency": "daily", "email": "bo@old.org"}
    resp = await c.post("/account/digest", json=body, headers=_as(uid, "bo"))
    assert resp.status_code == 200
    await db.update_oidc_dashboard_user(
        uid, email="bo@new.org", display_name=None, is_admin=False
    )
    assert [s["address"] for s in await db.list_digest_subscribers()] == ["bo@new.org"]


async def test_no_account_no_digest(dash_client: DashClient) -> None:
    c, _ = dash_client
    resp = await c.post("/account/digest", json={"frequency": "none"})
    assert resp.status_code == 403


def test_migration_round_trip(tmp_path: Path) -> None:
    dbfile = tmp_path / "changes.db"
    cfg = _cfg(dbfile)

    def columns(table: str) -> set[str]:
        with contextlib.closing(sqlite3.connect(dbfile)) as con:
            return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}

    command.upgrade(cfg, "042_catalog_changes")
    assert "digest_frequency" in columns("dashboard_users")
    command.downgrade(cfg, "041_api_key_provider_access")
    assert "digest_frequency" not in columns("dashboard_users")
    assert not columns("catalog_changes")
    command.upgrade(cfg, "042_catalog_changes")
    assert columns("catalog_snapshot") == {"id", "data"}
