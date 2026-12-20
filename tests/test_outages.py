"""Providers and models that are down: skipped at once, back when they work."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
from pytest_httpx import HTTPXMock

from llama_router.config import settings
from llama_router.database import Database
from llama_router.models import ProviderModel, ProviderProtocol, ProviderStatus
from llama_router.outages import (
    FIRST_RETRY_S,
    TRIAL_S,
    Failure,
    OutageTracker,
    classify,
)
from llama_router.provider_manager import ProviderManager
from llama_router.recovery import RecoveryProber
from llama_router.router import PinUnavailableError, Router, RoutingPreferences

CHAT = "/v1/chat/completions"
EMBED = "/v1/embeddings"
HANG = Failure("model", "ReadTimeout", hang=True)
UNREACHABLE = Failure("provider", "ConnectError", unreachable=True)
ERROR_500 = Failure("model", "HTTP 500", suspect=True)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def pm(db: Database, clock: Clock) -> ProviderManager:
    pm = ProviderManager(db)
    pm.stats._clock = clock
    pm.stats.outages._clock = clock
    return pm


@pytest.fixture
def rt(db: Database, pm: ProviderManager) -> Router:
    rt = Router(db, pm)
    pm.attach_router(rt)
    return rt


async def _provider(
    db: Database, name: str, models: tuple[str, ...] = ("m",), locality: str = "local"
) -> int:
    p = await db.add_provider(name, ProviderProtocol.OPENAI)
    pid = p.require_id()
    await db.update_provider_settings(pid, locality=locality)
    await db.add_address(pid, f"http://{name}.test")
    for a in await db.get_addresses(pid):
        await db.set_address_live(a.require_id(), True)
    await db.update_provider_status(pid, ProviderStatus.IDLE)
    await db.set_provider_models(
        pid, [ProviderModel(provider_id=pid, name=m) for m in models]
    )
    return pid


async def _routed(
    rt: Router,
    model: str = "m",
    path: str = CHAT,
    session: str | None = None,
    prefs: RoutingPreferences | None = None,
) -> tuple[int, str]:
    r = await rt.route(model, path, prefs, session=session)
    assert r is not None
    return r.provider.require_id(), r.model_key


def _fail(pm: ProviderManager, pid: int, failure: Failure, model: str = "m") -> None:
    pm.stats.outages.failed(pid, model, "generate", failure, local=True)


# --- Routing around ---


async def test_session_leaves_a_provider_that_hangs(
    db: Database, pm: ProviderManager, rt: Router
) -> None:
    """The reported bug: one timeout per two minutes never opened the circuit,
    so the conversation stayed on a provider that never answered."""
    await _provider(db, "a")
    await _provider(db, "b")
    bound, _ = await _routed(rt, session="1:m:s")
    assert (await _routed(rt, session="1:m:s"))[0] == bound
    _fail(pm, bound, HANG)
    moved, _ = await _routed(rt, session="1:m:s")
    assert moved != bound
    # Once moved, it stays, even when the first one is back.
    pm.stats.outages.succeeded(bound, "m", "generate")
    assert (await _routed(rt, session="1:m:s"))[0] == moved


async def test_one_model_down_leaves_the_others_alone(
    db: Database, pm: ProviderManager, rt: Router
) -> None:
    a = await _provider(db, "a", ("m", "x", "y"))
    b = await _provider(db, "b", ("m",))
    _fail(pm, a, HANG)
    assert (await _routed(rt))[0] == b
    assert (await _routed(rt, "x"))[0] == a
    prefs = RoutingPreferences(allowed_providers=frozenset({a}))
    assert (await _routed(rt, path=EMBED, prefs=prefs))[0] == a


async def test_unreachable_provider_is_down_for_every_model(
    db: Database, pm: ProviderManager, rt: Router
) -> None:
    a = await _provider(db, "a", ("m", "x"))
    b = await _provider(db, "b", ("m", "x"))
    _fail(pm, a, UNREACHABLE)
    assert (await _routed(rt, "x"))[0] == b


async def test_two_hung_models_take_the_provider_down(
    db: Database, pm: ProviderManager
) -> None:
    out = pm.stats.outages
    _fail(pm, 1, HANG, "m")
    assert out.blocking(1, "z", "generate") is None
    _fail(pm, 1, HANG, "x")
    assert out.blocking(1, "z", "generate") is not None
    out.succeeded(1, "x", "generate")
    assert out.blocking(1, "z", "generate") is None


async def test_a_single_500_is_forgiven(pm: ProviderManager) -> None:
    out = pm.stats.outages
    _fail(pm, 1, ERROR_500)
    assert out.blocking(1, "m", "generate") is None
    out.succeeded(1, "m", "generate")
    _fail(pm, 1, ERROR_500)
    assert out.blocking(1, "m", "generate") is None
    _fail(pm, 1, ERROR_500)
    assert out.blocking(1, "m", "generate") is not None


async def test_when_all_are_down_they_take_turns(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    a = await _provider(db, "a")
    b = await _provider(db, "b")
    _fail(pm, a, HANG)
    clock.t += 1
    _fail(pm, b, HANG)
    assert (await _routed(rt, session="1:m:s"))[0] == a
    clock.t += 1
    _fail(pm, a, HANG)
    assert (await _routed(rt, session="1:m:s"))[0] == b


async def test_fallback_model_serves_when_the_model_is_down_everywhere(
    db: Database, pm: ProviderManager, rt: Router
) -> None:
    a = await _provider(db, "a")
    b = await _provider(db, "b", ("backup",))
    await db.set_model_fallback("m", "backup")
    assert (await _routed(rt))[0] == a
    _fail(pm, a, HANG)
    assert await _routed(rt) == (b, "backup")
    # A key without fallbacks still gets its model's provider.
    assert await _routed(rt, prefs=RoutingPreferences(allow_fallback=False)) == (a, "m")


async def test_pins(db: Database, pm: ProviderManager, rt: Router) -> None:
    a = await _provider(db, "a")
    b = await _provider(db, "b")
    _fail(pm, a, HANG)
    pins = {"m": a}
    assert (await _routed(rt, prefs=RoutingPreferences(pinned_providers=pins)))[0] == b
    strict = RoutingPreferences(pinned_providers=pins, strict_pins=True)
    try:
        assert (await _routed(rt, prefs=strict))[0] == a
    except PinUnavailableError:
        pytest.fail("a strict pin is tried even while its provider is down")


async def test_chaos_mode_avoids_what_is_down(
    db: Database, pm: ProviderManager, rt: Router
) -> None:
    a = await _provider(db, "a")
    b = await _provider(db, "b")
    _fail(pm, a, HANG)
    prefs = RoutingPreferences(mode="chaos")
    assert {(await _routed(rt, prefs=prefs))[0] for _ in range(20)} == {b}


async def test_explain_says_why(db: Database, pm: ProviderManager, rt: Router) -> None:
    a = await _provider(db, "a")
    b = await _provider(db, "b")
    _fail(pm, a, HANG)
    out = await rt.explain("m", CHAT)
    assert out["chosen"]["provider_id"] == b
    rows = {r["provider_id"]: r for r in out["steps"][0]["candidates"]}
    assert "down (ReadTimeout)" in rows[a]["excluded"]
    assert rows[b]["excluded"] is None
    _fail(pm, b, HANG)
    out = await rt.explain("m", CHAT)
    rows = {r["provider_id"]: r for r in out["steps"][0]["candidates"]}
    chosen = out["chosen"]["provider_id"]
    assert any("down" in w for w in rows[chosen]["warnings"])


# --- Coming back ---


def test_one_trial_at_a_time_with_growing_waits(clock: Clock) -> None:
    out = OutageTracker(clock)
    key = (1, "m", "generate")
    out.failed(*key, HANG, local=False)
    assert out.blocking(*key)
    clock.t += FIRST_RETRY_S
    assert out.blocking(*key) is None
    trial = out.claim_trial(*key)
    assert trial is not None
    assert out.blocking(*key)  # others wait for the trial's outcome
    out.failed(*key, HANG, local=False, trial=trial)
    clock.t += FIRST_RETRY_S
    assert out.blocking(*key)  # twice the wait now
    clock.t += FIRST_RETRY_S
    trial = out.claim_trial(*key)
    out.succeeded(*key)
    assert out.blocking(*key) is None
    assert not out.any()


async def test_prober_asks_a_local_model_for_a_token(
    db: Database, pm: ProviderManager, clock: Clock, httpx_mock: HTTPXMock
) -> None:
    a = await _provider(db, "a")
    provider = await db.get_provider(a)
    assert provider is not None
    await pm._rebuild_clients(provider)
    out = pm.stats.outages
    out.prober_running = out.check_models = True
    prober = RecoveryProber(pm)
    _fail(pm, a, HANG)
    prober.tick()
    assert not httpx_mock.get_requests()  # not due yet

    url = "http://a.test/v1/chat/completions"
    httpx_mock.add_exception(httpx.ReadTimeout("still hung"), url=url)
    clock.t += FIRST_RETRY_S
    assert out.blocking(a, "m", "generate")  # live requests leave it alone
    prober.tick()
    await prober.wait()
    assert out.blocking(a, "m", "generate")

    httpx_mock.add_response(url=url, json={"choices": []})
    clock.t += 2 * FIRST_RETRY_S
    prober.tick()
    await prober.wait()
    assert out.blocking(a, "m", "generate") is None
    await pm.clients.close_all()


async def test_cloud_models_are_never_probed(pm: ProviderManager, clock: Clock) -> None:
    out = pm.stats.outages
    out.prober_running = out.check_models = True
    out.failed(1, "m", "generate", HANG, local=False)
    clock.t += FIRST_RETRY_S
    assert out.due() == []
    assert out.blocking(1, "m", "generate") is None  # a live request tries


async def test_unreachable_provider_gets_a_health_check(
    db: Database,
    pm: ProviderManager,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = await _provider(db, "a")
    out = pm.stats.outages
    out.prober_running = True
    reachable = False

    async def probe(*_: object) -> bool:
        return reachable

    async def nothing(*_: object) -> None:
        return None

    monkeypatch.setattr(pm, "_probe_address_once", probe)
    monkeypatch.setattr(pm, "_discover_provider", nothing)
    monkeypatch.setattr(settings, "auto_probe_enabled", False)
    prober = RecoveryProber(pm)
    _fail(pm, a, UNREACHABLE)
    clock.t += FIRST_RETRY_S
    prober.tick()
    await prober.wait()
    provider = await db.get_provider(a)
    assert provider is not None
    assert provider.status == ProviderStatus.OFFLINE
    reachable = True
    clock.t += 2 * FIRST_RETRY_S
    prober.tick()
    await prober.wait()
    assert out.active() == []
    await pm.clients.close_all()


# --- Learning from calls ---


async def _silence() -> AsyncIterator[bytes]:
    await asyncio.Event().wait()
    yield b""


async def test_a_stall_diverts_new_requests_before_the_timeout(clock: Clock) -> None:
    out = OutageTracker(clock)
    stream = out.watch_stream(_silence(), 1, "m", CHAT, local=True)
    waiting = asyncio.ensure_future(anext(aiter(stream)))
    await asyncio.sleep(0)
    clock.t += 59
    out.find_stalls(60.0)
    assert out.blocking(1, "m", "generate") is None
    clock.t += 1
    out.find_stalls(60.0)
    blocked = out.blocking(1, "m", "generate")
    assert blocked is not None
    assert blocked.stalled
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def _waiting(out: OutageTracker, pid: int = 1) -> asyncio.Future[bytes]:
    stream = out.watch_stream(_silence(), pid, "m", CHAT, local=True)
    waiting = asyncio.ensure_future(anext(aiter(stream)))
    await asyncio.sleep(0)
    return waiting


async def _leave(waiting: asyncio.Future[bytes]) -> None:
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def test_a_queue_behind_a_working_stream_is_not_a_stall(clock: Clock) -> None:
    out = OutageTracker(clock)
    waiting = await _waiting(out)
    clock.t += 50
    out.succeeded(1, "m", "generate")
    clock.t += 20
    out.find_stalls(60.0)
    assert out.blocking(1, "m", "generate") is None
    await _leave(waiting)


async def test_a_stall_does_not_switch_models(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    a = await _provider(db, "a")
    await _provider(db, "b", ("backup",))
    await db.set_model_fallback("m", "backup")
    out = pm.stats.outages
    waiting = await _waiting(out, a)
    clock.t += 60
    out.find_stalls(60.0)
    assert out.blocking(a, "m", "generate") is not None
    assert await _routed(rt) == (a, "m")
    await _leave(waiting)


def test_a_slow_unstreamed_answer_is_not_a_stall(clock: Clock) -> None:
    out = OutageTracker(clock)
    with out.watch(1, "m", CHAT, local=True):
        clock.t += 600
        out.find_stalls(60.0)
        assert out.blocking(1, "m", "generate") is None


def test_the_request_deadline_is_not_the_models_failure(clock: Clock) -> None:
    out = OutageTracker(clock)
    for _ in range(3):
        with (
            pytest.raises(asyncio.CancelledError),
            out.watch(1, "m", CHAT, local=True),
        ):
            raise asyncio.CancelledError
    assert not out.any()


def test_a_long_answer_timing_out_counts_when_it_repeats(clock: Clock) -> None:
    out = OutageTracker(clock)
    for expected in (False, True):
        with (
            pytest.raises(httpx.ReadTimeout),
            out.watch(1, "m", CHAT, local=True, long_answer=True),
        ):
            raise httpx.ReadTimeout("x")
        assert (out.blocking(1, "m", "generate") is not None) is expected


async def test_an_empty_stream_ends_the_outage(clock: Clock) -> None:
    async def empty() -> AsyncIterator[bytes]:
        chunks: list[bytes] = []
        for chunk in chunks:
            yield chunk

    out = OutageTracker(clock)
    out.failed(1, "m", "generate", HANG, local=False)
    assert [c async for c in out.watch_stream(empty(), 1, "m", CHAT, local=False)] == []
    assert not out.any()


async def _recovering(
    db: Database, pm: ProviderManager, clock: Clock
) -> tuple[int, tuple[int, str, str]]:
    a = await _provider(db, "a")
    key = (a, "m", "generate")
    pm.stats.outages.failed(*key, HANG, local=False)
    clock.t += FIRST_RETRY_S
    return a, key


async def test_a_burst_sends_one_trial(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    a, key = await _recovering(db, pm, clock)
    b = await _provider(db, "b")
    out = pm.stats.outages
    only_a = RoutingPreferences(allowed_providers=frozenset({a}))
    first = await rt.route("m", CHAT, only_a)
    assert first is not None
    assert first.trial is not None
    # The rest of the burst goes elsewhere, however long the first queues.
    clock.t += 60
    assert [(await _routed(rt))[0] for _ in range(3)] == [b, b, b]
    with out.watch(a, "m", CHAT, local=False, trial=first.trial):
        clock.t += TRIAL_S - 1
        assert out.blocking(*key) is not None
    assert out.blocking(*key) is None


async def test_a_dropped_request_gives_up_its_trial(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    _, key = await _recovering(db, pm, clock)
    out = pm.stats.outages
    result = await rt.route("m", CHAT)
    assert result is not None
    assert out.blocking(*key) is not None
    del result  # refused, or sent elsewhere
    assert out.blocking(*key) is None


async def test_only_the_trial_settles_the_trial(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    a, key = await _recovering(db, pm, clock)
    out = pm.stats.outages
    result = await rt.route("m", CHAT)
    assert result is not None
    assert result.trial is not None
    # A strict pin or a chosen provider is sent here without a claim.
    with pytest.raises(httpx.ReadTimeout), out.watch(a, "m", CHAT, local=False):
        raise httpx.ReadTimeout("x")
    assert out.active()[0]["failures"] == 1
    assert result.trial.holds(clock.t)
    with (
        pytest.raises(httpx.ReadTimeout),
        out.watch(a, "m", CHAT, local=False, trial=result.trial),
    ):
        raise httpx.ReadTimeout("x")
    assert out.active()[0]["failures"] == 2
    assert out.blocking(*key) is not None


async def test_an_inconclusive_trial_lets_the_next_one_try(
    db: Database, pm: ProviderManager, rt: Router, clock: Clock
) -> None:
    a, key = await _recovering(db, pm, clock)
    out = pm.stats.outages
    result = await rt.route("m", CHAT)
    assert result is not None
    with (
        pytest.raises(httpx.PoolTimeout),
        out.watch(a, "m", CHAT, local=False, trial=result.trial),
    ):
        raise httpx.PoolTimeout("x")
    assert out.blocking(*key) is None


async def test_clients_giving_up_twice_mark_the_model(clock: Clock) -> None:
    out = OutageTracker(clock)
    for expected in (False, True):
        waiting = asyncio.ensure_future(
            anext(aiter(out.watch_stream(_silence(), 1, "m", CHAT, local=True)))
        )
        await asyncio.sleep(0)
        clock.t += 20
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert (out.blocking(1, "m", "generate") is not None) is expected


@pytest.mark.parametrize(
    ("exc", "scope"),
    [
        (httpx.ConnectError("x"), "provider"),
        (httpx.ReadTimeout("x"), "model"),
        (httpx.RemoteProtocolError("x"), "model"),
        (httpx.PoolTimeout("x"), None),
        (ValueError("x"), None),
    ],
)
def test_classify_transport(exc: Exception, scope: str | None) -> None:
    failure = classify(exc)
    assert (failure.scope if failure else None) == scope


@pytest.mark.parametrize(
    ("code", "scope"),
    [
        (400, None),
        (401, "provider"),
        (403, "model"),
        (404, "model"),
        (422, None),
        (429, None),
        (500, "model"),
        (501, None),
        (503, "model"),
    ],
)
def test_classify_status(code: int, scope: str | None) -> None:
    request = httpx.Request("POST", "http://x.test/")
    failure = classify(
        httpx.HTTPStatusError(
            "x", request=request, response=httpx.Response(code, request=request)
        )
    )
    assert (failure.scope if failure else None) == scope
