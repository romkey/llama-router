"""What is down right now: whole providers, and single models on a provider.

The failure rates in ``routing_stats`` say how often a provider fails; they
decay with time, so a backend that hangs (one failure per two-minute read
timeout) never fails often enough to trip them. This module holds the
sharper signal: something just failed in a way another provider would not.
The router skips it at once, for new requests and for sessions bound to it,
while anything else can serve the request.

Two scopes:

- *provider*: it can't be reached, or it refuses the router's credentials;
- *model*: one model on it hangs, crashes, errors or is gone while the
  provider's other models may be fine. Failures count per kind of endpoint
  (generation, embeddings...). When two models hang, the provider is
  treated as down.

Coming back: ``recovery.RecoveryProber`` checks in the background, at growing
intervals, where a check is free (local providers). Elsewhere one live
request at a time is let through as a trial. Any success ends the outage.
Nothing here does I/O or touches the database.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

import httpx

from .endpoints import EMBED, GENERATE, endpoint_class

logger = logging.getLogger(__name__)

type Scope = Literal["provider", "model"]
# (model, endpoint class) for a model; None for the whole provider.
type Target = tuple[str, str] | None

# Wait before the first recovery attempt; doubles with every failure.
FIRST_RETRY_S = 5.0
MAX_RETRY_S = 300.0
# A recovered target that fails again within this long resumes its backoff.
REMEMBER_S = 900.0
# One trial request may run this long before another is let through.
TRIAL_S = 60.0
# Longest a routed request may wait in line before another may be the trial.
CLAIM_S = 180.0
# A target the prober should have checked by now, but hasn't: allow a trial.
PROBE_GRACE_S = 180.0
# HTTP 500s in a row before a model counts as down: one may be the request's
# own fault.
SUSPECT_FAILURES = 2
# A client that gives up after this long without a byte is a sign of a hang.
ABANDONED_S = 15.0
# Hanging models that make the whole provider count as down.
HUNG_MODELS = 2
# A wait this many times the usual is a stall (when that is longer than the
# configured time).
STALL_FACTOR = 3.0
# Kinds of endpoint a recovery check knows how to ask.
PROBED_CLASSES = frozenset({GENERATE, EMBED})


@dataclass(frozen=True, slots=True)
class Failure:
    """What one failed upstream call says about the provider."""

    scope: Scope
    reason: str
    # The provider took the request and never answered.
    hang: bool = False
    # Could be the request's fault: only counts when it repeats.
    suspect: bool = False
    # A reachability check can tell when it is over.
    unreachable: bool = False


def classify(exc: BaseException) -> Failure | None:
    """What *exc* says about the provider, or None when nothing: a client
    error, a full provider (HTTP 429, no free connection), a router error."""
    from .v1_client import NoReachableAddressError

    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        reason = f"HTTP {code}"
        if code == 401:
            return Failure("provider", reason)
        if code in (403, 404, 408, 502, 503, 504):
            return Failure("model", reason)
        if code >= 500 and code != 501:
            return Failure("model", reason, suspect=True)
        return None
    if isinstance(
        exc, (httpx.ConnectError, httpx.ConnectTimeout, NoReachableAddressError)
    ):
        return Failure("provider", type(exc).__name__, unreachable=True)
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)):
        return Failure("model", type(exc).__name__, hang=True)
    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)):
        return Failure("model", type(exc).__name__)
    return None


class Trial:
    """One request's claim to be the one that tries a target again.

    Owned by the routed request and only weakly known to the outage, so a
    request that is refused or sent elsewhere gives it up by going away.
    """

    __slots__ = ("__weakref__", "_until")

    def __init__(self, until: float) -> None:
        self._until = until

    def holds(self, now: float) -> bool:
        return now < self._until

    def sent(self, now: float) -> None:
        """The request leaves the queue: time its answer from here."""
        if self.holds(now):
            self._until = now + TRIAL_S

    def release(self) -> None:
        self._until = 0.0


@dataclass(slots=True)
class Outage:
    provider_id: int
    target: Target
    reason: str
    since: float
    # When recovery is next tried.
    retry_at: float
    strikes: int = 0
    active: bool = False
    hang: bool = False
    unreachable: bool = False
    # The live request trying it, while there is one.
    trial: weakref.ref[Trial] | None = None
    # A stall seen while a request still waits: its next byte ends it.
    stalled: bool = False
    # The prober checks it; live requests stay away until it has.
    probed: bool = False
    last_failure: float = 0.0


@dataclass(slots=True, eq=False)
class Wait:
    """One streamed upstream call in flight, and since when it has been silent."""

    provider_id: int
    target: tuple[str, str]
    local: bool
    # None while nothing is awaited from the upstream.
    silent_since: float | None
    usual_s: float = 0.0
    trial: Trial | None = None
    stalled: bool = False


class OutageTracker:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._entries: dict[int, dict[Target, Outage]] = {}
        self._waits: set[Wait] = set()
        # When each (provider, model) last sent anything.
        self._heard: dict[tuple[int, str], float] = {}
        # Set while a RecoveryProber runs (see there), and whether it may
        # run a token of inference to check a model.
        self.prober_running = False
        self.check_models = False
        # Usual seconds to a first byte, by provider, model and class.
        self.usual_wait_s: Callable[[int, str, str], float] = lambda pid, model, cls: (
            0.0
        )

    # --- Routing ---

    def blocking(self, provider_id: int, model: str, cls: str) -> Outage | None:
        """The outage keeping requests for *model* off the provider, if any."""
        entries = self._entries.get(provider_id)
        if not entries:
            return None
        now = self._clock()
        for target in (None, (model, cls)):
            o = entries.get(target)
            if o is not None and self._blocks(o, now):
                return o
        hung = [o for o in entries.values() if o.hang and self._blocks(o, now)]
        if len({o.target[0] for o in hung if o.target}) >= HUNG_MODELS:
            return hung[0]
        return None

    @staticmethod
    def _blocks(o: Outage, now: float) -> bool:
        if not o.active:
            return False
        trial = o.trial() if o.trial is not None else None
        if trial is not None and trial.holds(now):
            return True
        return now < o.retry_at + (PROBE_GRACE_S if o.probed else 0.0)

    def any(self) -> bool:
        return bool(self._entries)

    def last_failure(self, provider_id: int) -> float:
        """When the provider last failed, to try the least recent first."""
        entries = self._entries.get(provider_id, {})
        return max((o.last_failure for o in entries.values()), default=0.0)

    def claim_trial(self, provider_id: int, model: str, cls: str) -> Trial | None:
        """A request was routed here. If the target was down until now, the
        request is its trial: the claim returned holds others back for as
        long as the request keeps it."""
        entries = self._entries.get(provider_id)
        if not entries:
            return None
        now = self._clock()
        found = (entries.get(None), entries.get((model, cls)))
        lapsed = [
            o for o in found if o is not None and o.active and not self._blocks(o, now)
        ]
        if not lapsed:
            return None
        trial = Trial(now + CLAIM_S)
        for o in lapsed:
            o.trial = weakref.ref(trial)
        return trial

    # --- Outcomes ---

    def failed(
        self,
        provider_id: int,
        model: str,
        cls: str,
        failure: Failure,
        *,
        local: bool,
        stalled: bool = False,
        trial: Trial | None = None,
    ) -> None:
        """An upstream call failed. *local* providers may be checked with a
        token of inference; *stalled* says the call is still waiting.
        *trial* is the call's claim, if it had one: its failure is news."""
        target: Target = None if failure.scope == "provider" else (model, cls)
        now = self._clock()
        entries = self._entries.setdefault(provider_id, {})
        o = entries.get(target)
        if o is None or (not o.active and now - o.last_failure > REMEMBER_S):
            o = entries[target] = Outage(
                provider_id, target, failure.reason, since=now, retry_at=now
            )
        already_blocking = self._blocks(o, now) and not (
            trial is not None and o.trial is not None and o.trial() is trial
        )
        o.last_failure = now
        o.reason = failure.reason
        o.stalled = stalled and (o.stalled or not already_blocking)
        if already_blocking:
            # Requests sent before it was found down: no new information.
            o.hang = o.hang or failure.hang
            return
        o.strikes += 1
        if failure.suspect and not o.active and o.strikes < SUSPECT_FAILURES:
            return
        self._open(o, failure, now, local)

    def _open(self, o: Outage, failure: Failure, now: float, local: bool) -> None:
        if not o.active:
            o.since = now
            logger.warning("Routing around %s: %s", self._describe(o), failure.reason)
        o.active = True
        o.trial = None
        o.hang = failure.hang
        o.unreachable = failure.unreachable
        o.probed = self.prober_running and (
            failure.unreachable
            or (
                self.check_models
                and local
                and o.target is not None
                and o.target[1] in PROBED_CLASSES
            )
        )
        o.retry_at = now + _backoff(o.strikes)

    def succeeded(self, provider_id: int, model: str, cls: str) -> None:
        """A live request was answered: the provider and model work."""
        self._heard[(provider_id, model)] = self._clock()
        entries = self._entries.get(provider_id)
        if not entries:
            return
        for target in (None, (model, cls)):
            o = entries.pop(target, None)
            if o is not None and o.active:
                logger.info("%s is answering again", self._describe(o))
        if not entries:
            self._entries.pop(provider_id, None)

    def recovered(self, o: Outage) -> None:
        """A background check passed. The strikes are remembered, so a target
        that passes checks but fails requests is retried less and less."""
        if o.active:
            logger.info("%s recovered", self._describe(o))
        o.active = False

    def still_down(self, o: Outage, reason: str | None = None) -> None:
        o.strikes += 1
        o.last_failure = self._clock()
        o.reason = reason or o.reason
        o.stalled = False
        o.retry_at = o.last_failure + _backoff(o.strikes)

    def reachable(self, provider_id: int) -> None:
        """A health check reached the provider."""
        o = self._entries.get(provider_id, {}).get(None)
        if o is not None and o.unreachable:
            self.recovered(o)

    def forget(self, provider_id: int) -> None:
        """The provider was edited, refreshed by hand or removed."""
        self._entries.pop(provider_id, None)
        for key in [k for k in self._heard if k[0] == provider_id]:
            del self._heard[key]

    # --- Calls in flight ---

    def _abandoned(self, wait: Wait) -> None:
        """The client left (or the deadline passed) while nothing came."""
        since = wait.silent_since
        if since is not None and self._clock() - since >= ABANDONED_S:
            self.failed(
                wait.provider_id,
                *wait.target,
                Failure("model", "no answer before the client left", suspect=True),
                local=wait.local,
                trial=wait.trial,
            )

    def _raised(self, wait: Wait, exc: BaseException) -> None:
        failure = classify(exc)
        if failure is not None:
            self.failed(
                wait.provider_id,
                *wait.target,
                failure,
                local=wait.local,
                trial=wait.trial,
            )

    @contextmanager
    def watch(
        self,
        provider_id: int,
        model: str,
        path: str,
        *,
        local: bool,
        trial: Trial | None = None,
        long_answer: bool = False,
    ) -> Iterator[None]:
        """Learn from one unstreamed upstream call made in the block.

        Its silence says nothing, since the answer comes all at once: only
        how it ends counts, and not when the request deadline cancels it.
        *trial* is the claim the request was routed with.
        *long_answer* says it asked for so much that a read timeout may be
        its own doing, so one counts only when it repeats.
        """
        cls = endpoint_class(path)
        if trial is not None:
            trial.sent(self._clock())
        try:
            yield
        except Exception as exc:
            failure = classify(exc)
            if failure is not None:
                if long_answer and isinstance(exc, httpx.ReadTimeout):
                    failure = replace(failure, suspect=True)
                self.failed(provider_id, model, cls, failure, local=local, trial=trial)
            raise
        else:
            self.succeeded(provider_id, model, cls)
        finally:
            if trial is not None:
                trial.release()

    async def watch_stream(
        self,
        chunks: AsyncIterator[bytes],
        provider_id: int,
        model: str,
        path: str,
        *,
        local: bool,
        trial: Trial | None = None,
    ) -> AsyncIterator[bytes]:
        """*chunks*, learning from how they come (or don't)."""
        cls = endpoint_class(path)
        if trial is not None:
            trial.sent(self._clock())
        wait = Wait(
            provider_id,
            (model, cls),
            local,
            self._clock(),
            self.usual_wait_s(provider_id, model, cls),
            trial,
        )
        self._waits.add(wait)
        first = True
        try:
            async for chunk in chunks:
                wait.silent_since = None
                self._heard[(provider_id, model)] = self._clock()
                if first or wait.stalled:
                    self.succeeded(provider_id, *wait.target)
                    first = wait.stalled = False
                yield chunk
                wait.silent_since = self._clock()
            if first:
                self.succeeded(provider_id, *wait.target)  # an empty answer
        except asyncio.CancelledError:
            self._abandoned(wait)
            raise
        except Exception as exc:
            self._raised(wait, exc)
            raise
        finally:
            self._waits.discard(wait)
            if trial is not None:
                trial.release()
            aclose = getattr(chunks, "aclose", None)
            if aclose is not None:
                await aclose()

    def find_stalls(self, limit_s: float) -> None:
        """Mark what has kept a request waiting in silence for *limit_s* (or
        well past its usual time, if longer). The request itself goes on
        waiting; new ones go elsewhere, until an answer or check arrives."""
        if limit_s <= 0:
            return
        now = self._clock()
        for wait in list(self._waits):
            since = wait.silent_since
            limit = max(limit_s, STALL_FACTOR * wait.usual_s)
            if wait.stalled or since is None or now - since < limit:
                continue
            heard = self._heard.get((wait.provider_id, wait.target[0]))
            if heard is not None and now - heard < limit:
                continue  # busy answering others: queued, not stuck
            wait.stalled = True
            self.failed(
                wait.provider_id,
                *wait.target,
                Failure("model", f"no answer for {now - since:.0f}s", hang=True),
                local=wait.local,
                stalled=True,
                trial=wait.trial,
            )

    # --- Recovery and reporting ---

    def due(self) -> list[Outage]:
        """Outages the prober should check now, at most one per provider:
        the provider itself first, then whatever has waited longest."""
        now = self._clock()
        out = []
        for entries in self._entries.values():
            ready = [
                o
                for o in entries.values()
                if o.active and o.probed and o.retry_at <= now
            ]
            if ready:
                out.append(min(ready, key=lambda o: (o.target is not None, o.retry_at)))
        return out

    def is_current(self, o: Outage) -> bool:
        return self._entries.get(o.provider_id, {}).get(o.target) is o and o.active

    def active(self) -> list[dict[str, Any]]:
        """Everything down now, for the dashboard and metrics."""
        now = self._clock()
        return [
            {
                "provider_id": o.provider_id,
                "model": o.target[0] if o.target else None,
                "endpoint_class": o.target[1] if o.target else None,
                "reason": o.reason,
                "down_seconds": round(now - o.since, 1),
                "retry_in_seconds": round(max(0.0, o.retry_at - now), 1),
                "failures": o.strikes,
            }
            for entries in list(self._entries.values())
            for o in list(entries.values())
            if o.active
        ]

    def explain(self, o: Outage) -> str:
        what = "provider" if o.target is None else f"{o.target[0]} here"
        left = max(0.0, o.retry_at - self._clock())
        return f"{what} is down ({o.reason}); checked again in {left:.0f}s"

    @staticmethod
    def _describe(o: Outage) -> str:
        if o.target is None:
            return f"provider {o.provider_id}"
        return f"{o.target[0]} ({o.target[1]}) on provider {o.provider_id}"


def _backoff(strikes: int) -> float:
    return float(min(MAX_RETRY_S, FIRST_RETRY_S * 2 ** min(max(strikes, 1) - 1, 10)))
