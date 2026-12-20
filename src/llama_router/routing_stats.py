"""In-memory performance samples that feed the routing table.

Everything here is cheap to update from the request path: a few float
operations and a dict lookup. Samples are never persisted; the routing table
falls back to benchmarks until live samples arrive.

Three kinds of samples are kept:

- per address: a running tally of health-check round trips and failures;
- per provider: a health score from recent request outcomes and probes;
- per (provider, model, endpoint class): time to first token, generation
  speed, service time and failure rate.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .endpoints import GENERATE
from .outages import OutageTracker

# Weight of a new sample in the moving averages.
_ALPHA = 0.3
# A failure burst halves its weight every this many seconds without traffic,
# so a provider that was failing gets retried even if nothing is sent to it.
FAILURE_HALF_LIFE_S = 120.0
# A model that served a request this recently is assumed to still be loaded.
# Ollama's default keep_alive is five minutes; stay a little inside it.
WARM_WINDOW_S = 240.0
# Health-check samples kept per address (an hour at the default interval).
TALLY_WINDOW = 120
# A provider failing at least this share of recent requests (with enough of
# them) is skipped while another provider can serve the request.
PROVIDER_CIRCUIT_RATE = 0.5
PROVIDER_CIRCUIT_MIN_SAMPLES = 5
# A provider that answered a decision question without logprobs is not
# asked again for this long; then it is retried in case it was upgraded.
NO_LOGPROBS_TTL_S = 3600.0
# Recent failure rate for one model at which its candidates are skipped while
# others exist (see routing_table).
MODEL_CIRCUIT_RATE = 0.5
MODEL_CIRCUIT_MIN_SAMPLES = 3
# A live sample makes the routing table rescore only when it could change an
# ordering: a moving average that moved more than this fraction since the
# table was built (and by more than MIN_MOVE ms or tokens/s, so jitter on tiny
# values is ignored), a failure rate that moved by more than RATE_MOVE, or a
# circuit or warm flag that flipped.
SIGNIFICANT_MOVE = 0.10
MIN_MOVE = 1.0
RATE_MOVE = 0.10
_RATES = frozenset({"requests", "probes", "failures"})
# Prompt tokens per second assumed for a provider and model never measured,
# when weighing a session's prompt cache against the queue in front of it.
UNKNOWN_PROMPT_TPS = 500.0


@dataclass(slots=True)
class Ewma:
    value: float | None = None
    samples: int = 0

    def add(self, x: float) -> None:
        if self.value is None:
            self.value = x
        else:
            self.value += _ALPHA * (x - self.value)
        self.samples += 1


@dataclass(slots=True)
class DecayingRate:
    """Recent failure fraction (0..1) that decays toward 0 over time."""

    value: float = 0.0
    at: float = 0.0
    samples: int = 0

    def current(self, now: float) -> float:
        if self.value <= 0.0:
            return 0.0
        decay: float = 0.5 ** (max(0.0, now - self.at) / FAILURE_HALF_LIFE_S)
        return self.value * decay

    def add(self, failed: bool, now: float) -> None:
        v = self.current(now)
        self.value = v + _ALPHA * ((1.0 if failed else 0.0) - v)
        self.at = now
        self.samples += 1


@dataclass(slots=True)
class LatencyTally:
    """Running tally of one address's health-check round trips."""

    ewma: Ewma = field(default_factory=Ewma)
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=TALLY_WINDOW))
    checks: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    last_ms: float | None = None
    last_ok_at: float | None = None
    last_failed_at: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    total_ms: float = 0.0

    def add_ok(self, ms: float, now: float) -> None:
        self.ewma.add(ms)
        self.recent.append(ms)
        self.checks += 1
        self.consecutive_failures = 0
        self.last_ms = ms
        self.last_ok_at = now
        self.total_ms += ms
        self.min_ms = ms if self.min_ms is None else min(self.min_ms, ms)
        self.max_ms = ms if self.max_ms is None else max(self.max_ms, ms)

    def add_failure(self, now: float) -> None:
        self.checks += 1
        self.failures += 1
        self.consecutive_failures += 1
        self.last_failed_at = now

    def percentile(self, p: float) -> float | None:
        if not self.recent:
            return None
        ordered = sorted(self.recent)
        idx = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
        return ordered[idx]

    def to_dict(self) -> dict[str, Any]:
        ok = self.checks - self.failures
        return {
            "checks": self.checks,
            "failures": self.failures,
            "consecutive_failures": self.consecutive_failures,
            "ewma_ms": _r(self.ewma.value),
            "last_ms": _r(self.last_ms),
            "p50_ms": _r(self.percentile(50)),
            "p95_ms": _r(self.percentile(95)),
            "min_ms": _r(self.min_ms),
            "max_ms": _r(self.max_ms),
            "mean_ms": _r(self.total_ms / ok) if ok else None,
            "window": len(self.recent),
        }


@dataclass(slots=True)
class ModelStats:
    ttft_ms: Ewma = field(default_factory=Ewma)
    tokens_per_second: Ewma = field(default_factory=Ewma)
    # Dispatch to last byte for successful requests.
    duration_ms: Ewma = field(default_factory=Ewma)
    failures: DecayingRate = field(default_factory=DecayingRate)
    last_ok: float = 0.0
    # Plain counters since start-up, for the metrics endpoint.
    requests: int = 0
    errors: int = 0


@dataclass(slots=True, frozen=True)
class ProviderHealth:
    """How a provider has behaved recently, across all its models."""

    request_failure_rate: float
    probe_failure_rate: float
    request_samples: int
    circuit_open: bool

    @property
    def failure_rate(self) -> float:
        """Chance a request fails for provider-wide reasons (0..1)."""
        return 1.0 - (1.0 - self.request_failure_rate) * (1.0 - self.probe_failure_rate)

    @property
    def score(self) -> int:
        """0 (failing everything) to 100 (healthy)."""
        return round((1.0 - self.failure_rate) * 100)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "request_failure_rate": round(self.request_failure_rate, 4),
            "probe_failure_rate": round(self.probe_failure_rate, 4),
            "request_samples": self.request_samples,
            "circuit_open": self.circuit_open,
        }


HEALTHY = ProviderHealth(0.0, 0.0, 0, False)


def model_circuit_open(s: ModelStats, now: float) -> bool:
    """The model is failing too often here to be offered while others exist."""
    return (
        s.failures.samples >= MODEL_CIRCUIT_MIN_SAMPLES
        and s.failures.current(now) >= MODEL_CIRCUIT_RATE
    )


def _provider_circuit(rate: DecayingRate | None, now: float) -> bool:
    return (
        rate is not None
        and rate.samples >= PROVIDER_CIRCUIT_MIN_SAMPLES
        and rate.current(now) >= PROVIDER_CIRCUIT_RATE
    )


# Cooldown after a 429 without a usable Retry-After, and the longest one.
DEFAULT_BUSY_S = 10.0
MAX_BUSY_S = 300.0


def retry_after_seconds(value: str | None) -> float:
    """Seconds from a Retry-After header (delta or HTTP date), else the default."""
    raw = (value or "").strip()
    if not raw:
        return DEFAULT_BUSY_S
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(raw)
    except TypeError, ValueError:
        return DEFAULT_BUSY_S
    import datetime as _dt

    if when.tzinfo is None:
        when = when.replace(tzinfo=_dt.UTC)
    return max((when - _dt.datetime.now(_dt.UTC)).total_seconds(), 1.0)


class ProviderStats:
    """Health-check tallies, provider health and per-model request outcomes."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._tallies: dict[int, dict[int, LatencyTally]] = {}
        self._models: dict[tuple[int, str, str], ModelStats] = {}
        self._requests: dict[int, DecayingRate] = {}
        self._probes: dict[int, DecayingRate] = {}
        self._last_ok: dict[tuple[int, str], float] = {}
        self._listeners: list[Callable[[str], None]] = []
        # Until when each provider asked for no more requests (HTTP 429).
        self._busy_until: dict[int, float] = {}
        # When each provider last returned a chat completion with no logprobs.
        self._no_logprobs: dict[int, float] = {}
        # Every signal as the routing table last built saw it (mark_built).
        self._built: dict[tuple[Any, ...], float] = {}
        # Prompt processing speed per (provider, model), tokens per second.
        # Only session affinity reads it, so it never rescores the table.
        self._prompt_tps: dict[tuple[int, str], Ewma] = {}
        # What is down right now; read live by the router, not the table.
        self.outages = OutageTracker(clock)
        self.outages.usual_wait_s = self._usual_wait_s

    def _usual_wait_s(
        self, provider_id: int, model: str, cls: str, streamed: bool
    ) -> float:
        s = self._models.get((provider_id, model, cls))
        if s is None:
            return 0.0
        ms = (s.ttft_ms if streamed else s.duration_ms).value
        return (ms or 0.0) / 1000

    def now(self) -> float:
        return self._clock()

    def add_listener(self, fn: Callable[[str], None]) -> None:
        self._listeners.append(fn)

    def _changed(self, reason: str) -> None:
        for fn in self._listeners:
            fn(reason)

    def mark_built(self) -> None:
        """Remember every signal as the table about to be built sees it.

        Called before a build, so a sample that lands during the build is
        compared with what the build may have missed.
        """
        now = self._clock()
        built: dict[tuple[Any, ...], float] = {}
        for key, s in list(self._models.items()):
            for name, ewma in (
                ("ttft", s.ttft_ms),
                ("tps", s.tokens_per_second),
                ("duration", s.duration_ms),
            ):
                if ewma.value is not None:
                    built[(name, *key)] = ewma.value
        for pid, per_addr in list(self._tallies.items()):
            for aid, t in list(per_addr.items()):
                if t.ewma.value is not None:
                    built[("rtt", pid, aid)] = t.ewma.value
        for pid in {*self._requests, *self._probes, *self._no_logprobs} | {
            k[0] for k in list(self._models)
        }:
            built.update(self._decaying(pid, now))
        self._built = built

    def forget_built(self) -> None:
        """The build mark_built was taken for failed: every sample matters."""
        self._built = {}

    def _decaying(self, provider_id: int, now: float) -> dict[tuple[Any, ...], float]:
        """The provider's signals that change with time alone, flags as 0 or 1.

        Failure rates decay, warm models go cold and the logprobs verdict
        expires without any new sample arriving.
        """
        out: dict[tuple[Any, ...], float] = {}
        req = self._requests.get(provider_id)
        if req is not None:
            out[("requests", provider_id)] = req.current(now)
            out[("provider circuit", provider_id)] = float(_provider_circuit(req, now))
        probe = self._probes.get(provider_id)
        if probe is not None:
            out[("probes", provider_id)] = probe.current(now)
        out[("no logprobs", provider_id)] = float(self.lacks_logprobs(provider_id, now))
        for key, s in list(self._models.items()):
            if key[0] != provider_id:
                continue
            out[("failures", *key)] = s.failures.current(now)
            out[("circuit", *key)] = float(model_circuit_open(s, now))
            out[("warm", *key[:2])] = float(self.is_warm(provider_id, key[1], now))
        return out

    def _drifted(self, provider_id: int, now: float) -> bool:
        """Time alone moved one of the provider's signals enough to matter."""
        return any(
            self._rate_moved(key, value)
            if key[0] in _RATES
            # A flag: a flip matters.
            else value != self._built.get(key, 0.0)
            for key, value in self._decaying(provider_id, now).items()
        )

    def _moved(self, key: tuple[Any, ...], value: float | None) -> bool:
        """A moving average moved enough since the build to matter."""
        if value is None:
            return False
        base = self._built.get(key)
        if base is None:
            return True
        return abs(value - base) > max(SIGNIFICANT_MOVE * abs(base), MIN_MOVE)

    def _rate_moved(self, key: tuple[Any, ...], value: float) -> bool:
        return abs(value - self._built.get(key, 0.0)) > RATE_MOVE

    # --- Health checks ---

    def record_probe(
        self, provider_id: int, address_id: int, *, ok: bool, ms: float | None = None
    ) -> None:
        """One health check of one address: its round trip, or a failure."""
        now = self._clock()
        tally = self._tallies.setdefault(provider_id, {}).setdefault(
            address_id, LatencyTally()
        )
        if ok and ms is not None:
            tally.add_ok(ms, now)
        else:
            # Only the average round trip is routed on; whether the address
            # is live comes from the database.
            tally.add_failure(now)
        if self._moved(("rtt", provider_id, address_id), tally.ewma.value):
            self._changed("health check")

    def record_check(self, provider_id: int, *, ok: bool) -> None:
        """One whole health check of a provider: did any address answer?

        Feeds the provider's health score, so a provider that keeps dropping
        out is penalised for a while after it comes back. One dead address
        among live ones does not count against it.
        """
        now = self._clock()
        rate = self._probes.setdefault(provider_id, DecayingRate())
        rate.add(not ok, now)
        # Health checks come every cycle, so they also notice what time
        # alone changed: a circuit closing, a model going cold.
        if self._drifted(provider_id, now):
            self._changed("health check")

    def record_rtt(self, provider_id: int, address_id: int, ms: float) -> None:
        self.record_probe(provider_id, address_id, ok=True, ms=ms)

    def rtt_ms(
        self, provider_id: int, address_ids: list[int] | None = None
    ) -> float | None:
        """Best (lowest) moving-average round trip among *address_ids*."""
        per_addr = self._tallies.get(provider_id)
        if not per_addr:
            return None
        # A copy first: a table build reads this from a worker thread while
        # health checks may add addresses.
        values = [
            t.ewma.value
            for aid, t in list(per_addr.items())
            if t.ewma.value is not None and (address_ids is None or aid in address_ids)
        ]
        return min(values) if values else None

    def tally(self, provider_id: int, address_id: int) -> LatencyTally | None:
        return self._tallies.get(provider_id, {}).get(address_id)

    def address_rtt_ms(self, provider_id: int, address_id: int) -> float | None:
        t = self.tally(provider_id, address_id)
        return t.ewma.value if t else None

    # --- Request outcomes ---

    def record_request(
        self,
        provider_id: int,
        model: str,
        *,
        ok: bool,
        endpoint_class: str = GENERATE,
        ttft_ms: float | None = None,
        tokens_per_second: float | None = None,
        duration_ms: float | None = None,
    ) -> None:
        key = (provider_id, model, endpoint_class)
        s = self._models.get(key)
        if s is None:
            s = self._models[key] = ModelStats()
        now = self._clock()
        req = self._requests.setdefault(provider_id, DecayingRate())
        flags = self._flags(s, req, provider_id, model, now)
        s.requests += 1
        if not ok:
            s.errors += 1
        s.failures.add(not ok, now)
        req.add(not ok, now)
        if ok:
            s.last_ok = now
            self._last_ok[(provider_id, model)] = now
            if ttft_ms is not None and ttft_ms >= 0:
                s.ttft_ms.add(ttft_ms)
            if tokens_per_second is not None and tokens_per_second > 0:
                s.tokens_per_second.add(tokens_per_second)
            if duration_ms is not None and duration_ms >= 0:
                s.duration_ms.add(duration_ms)
        if (
            flags != self._flags(s, req, provider_id, model, now)
            or self._rate_moved(("failures", *key), s.failures.current(now))
            or self._rate_moved(("requests", provider_id), req.current(now))
            or self._moved(("ttft", *key), s.ttft_ms.value)
            or self._moved(("tps", *key), s.tokens_per_second.value)
            or self._moved(("duration", *key), s.duration_ms.value)
        ):
            self._changed("request")

    def record_prompt_speed(
        self, provider_id: int, model: str, tokens_per_second: float
    ) -> None:
        """Prompt tokens per second the provider reported for one request
        (llama.cpp ``timings``, Ollama ``prompt_eval_*``)."""
        if tokens_per_second <= 0:
            return
        self._prompt_tps.setdefault((provider_id, model), Ewma()).add(tokens_per_second)

    def prompt_tps(self, provider_id: int, model: str) -> float:
        """Running prompt speed on the provider, else UNKNOWN_PROMPT_TPS."""
        ewma = self._prompt_tps.get((provider_id, model))
        if ewma is None or ewma.value is None or ewma.value <= 0:
            return UNKNOWN_PROMPT_TPS
        return ewma.value

    def _flags(
        self,
        s: ModelStats,
        req: DecayingRate,
        provider_id: int,
        model: str,
        now: float,
    ) -> tuple[bool, bool, bool]:
        """The circuit and warm flags a request outcome can flip."""
        return (
            model_circuit_open(s, now),
            _provider_circuit(req, now),
            self.is_warm(provider_id, model, now),
        )

    def model(
        self, provider_id: int, model: str, endpoint_class: str = GENERATE
    ) -> ModelStats | None:
        return self._models.get((provider_id, model, endpoint_class))

    def model_entries(self) -> list[tuple[int, str, str, ModelStats]]:
        """Every (provider id, model, endpoint class, stats) with samples."""
        return [(pid, model, cls, s) for (pid, model, cls), s in self._models.items()]

    def is_warm(self, provider_id: int, model: str, now: float | None = None) -> bool:
        """The model served any request recently, so it is likely loaded."""
        last = self._last_ok.get((provider_id, model))
        if not last:
            return False
        t = self._clock() if now is None else now
        return t - last < WARM_WINDOW_S

    def provider_health(
        self, provider_id: int, now: float | None = None
    ) -> ProviderHealth:
        t = self._clock() if now is None else now
        req = self._requests.get(provider_id)
        probe = self._probes.get(provider_id)
        if req is None and probe is None:
            return HEALTHY
        return ProviderHealth(
            request_failure_rate=req.current(t) if req else 0.0,
            probe_failure_rate=probe.current(t) if probe else 0.0,
            request_samples=req.samples if req else 0,
            circuit_open=_provider_circuit(req, t),
        )

    # --- Rate limits ---

    def mark_busy(self, provider_id: int, seconds: float) -> None:
        """The provider answered 429: route around it for *seconds*.

        Not a failure: the provider is fine, just full (a cloud rate limit,
        or llama.cpp with every slot taken).
        """
        seconds = min(max(seconds, 1.0), MAX_BUSY_S)
        until = self._clock() + seconds
        if until > self._busy_until.get(provider_id, 0.0):
            self._busy_until[provider_id] = until

    def busy_for(self, provider_id: int, now: float | None = None) -> float:
        """Seconds left of the provider's rate-limit cooldown (0 when none)."""
        until = self._busy_until.get(provider_id)
        if until is None:
            return 0.0
        left = until - (self._clock() if now is None else now)
        if left <= 0:
            self._busy_until.pop(provider_id, None)
            return 0.0
        return left

    # --- Decision support ---

    def record_logprobs(self, provider_id: int, *, ok: bool) -> None:
        """Whether *provider_id* returned logprobs for a decision question."""
        if ok:
            if self._no_logprobs.pop(provider_id, None) is not None:
                self._changed("logprobs")
            return
        first = provider_id not in self._no_logprobs
        self._no_logprobs[provider_id] = self._clock()
        if first:
            self._changed("no logprobs")

    def lacks_logprobs(self, provider_id: int, now: float | None = None) -> bool:
        """Recently answered without logprobs, so it cannot emulate decisions."""
        seen = self._no_logprobs.get(provider_id)
        if seen is None:
            return False
        now = self._clock() if now is None else now
        return now - seen < NO_LOGPROBS_TTL_S

    def forget_provider(self, provider_id: int) -> None:
        self._busy_until.pop(provider_id, None)
        self.outages.forget(provider_id)
        self._tallies.pop(provider_id, None)
        self._requests.pop(provider_id, None)
        self._probes.pop(provider_id, None)
        self._no_logprobs.pop(provider_id, None)
        for key in [k for k in self._models if k[0] == provider_id]:
            del self._models[key]
        for ok_key in [k for k in self._last_ok if k[0] == provider_id]:
            del self._last_ok[ok_key]
        for tps_key in [k for k in self._prompt_tps if k[0] == provider_id]:
            del self._prompt_tps[tps_key]


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 2)
