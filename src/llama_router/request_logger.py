"""Helpers for logging dispatched API requests to the database."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from typing import Any

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

from . import metrics
from .background import on_drain
from .client_address import client_ip
from .config import settings
from .database import Database
from .endpoints import UNMETERED, endpoint_class, normalize_endpoint
from .httpx_errors import describe_httpx_error, forward_upstream_http_error
from .json_io import json_size
from .limits import DeadlineExceeded
from .models import Provider, RequestLog
from .pricing import Price, estimate_tokens
from .routing_stats import ProviderStats
from .spend import (
    EXTRA_RESERVATIONS_STATE,
    RESERVATION_STATE,
    TOKEN_RESERVATION_STATE,
    Reservation,
    TokenReservation,
    tracker_for,
)
from .timing import received_at

logger = logging.getLogger(__name__)

# Live request outcomes feed the routing table through these stats.
_stats: ProviderStats | None = None
# Prices requests by (provider id, model); the router's current price book.
_pricer: Callable[[int, str], Price | None] | None = None

# Upstream answers that say the provider, not the request, is the problem.
# 429 is left out: the provider is busy, not broken. Its client marks it busy
# for the Retry-After period instead (see ClientPool._response_hook).
_PROVIDER_FAULT_4XX = frozenset({401, 403, 404, 408})
_STATUS_RE = re.compile(r"^(?:HTTP |HTTPStatusError )(\d{3})")
# Final-chunk fields that give generation speed.
_EVAL_COUNT_RE = re.compile(rb'"eval_count"\s*:\s*(\d+)')
_EVAL_DURATION_RE = re.compile(rb'"eval_duration"\s*:\s*(\d+)')
_PREDICTED_PER_SECOND_RE = re.compile(rb'"predicted_per_second"\s*:\s*([0-9.eE+-]+)')
_COMPLETION_TOKENS_RE = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')
# Final-chunk fields that give prompt processing speed: Ollama's count and
# nanoseconds, llama.cpp's rate.
_PROMPT_EVAL_COUNT_RE = re.compile(rb'"prompt_eval_count"\s*:\s*(\d+)')
_PROMPT_EVAL_DURATION_RE = re.compile(rb'"prompt_eval_duration"\s*:\s*(\d+)')
_PROMPT_PER_SECOND_RE = re.compile(rb'"prompt_per_second"\s*:\s*([0-9.eE+-]+)')
# Token counts in a stream's last chunks: OpenAI usage, Responses API usage,
# Ollama's final chunk.
_PROMPT_TOKEN_RES = tuple(
    re.compile(p)
    for p in (
        rb'"prompt_tokens"\s*:\s*(\d+)',
        rb'"input_tokens"\s*:\s*(\d+)',
        rb'"prompt_eval_count"\s*:\s*(\d+)',
    )
)
_COMPLETION_TOKEN_RES = tuple(
    re.compile(p)
    for p in (
        rb'"completion_tokens"\s*:\s*(\d+)',
        rb'"output_tokens"\s*:\s*(\d+)',
        rb'"eval_count"\s*:\s*(\d+)',
    )
)
# Bytes kept from the start of a Messages stream (its message_start).
_HEAD_BYTES = 8192
MESSAGES_PATH = "/v1/messages"
# Chunks kept from the end of a stream to read those fields from.
_TAIL_CHUNKS = 3
# Request fields that cap the length of the answer.
_MAX_TOKEN_FIELDS = (
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "num_predict",
)
# Log status of a stream the client hung up on. Not an error, and not a
# sample for the routing stats either way.
STATUS_CANCELLED = "cancelled"


def attach_stats(stats: ProviderStats | None) -> None:
    """Send request outcomes to *stats* (the provider manager's)."""
    global _stats
    _stats = stats


def attach_pricer(pricer: Callable[[int, str], Price | None] | None) -> None:
    """Price logged requests with *pricer* (the router's ``price_for``)."""
    global _pricer
    _pricer = pricer


def usage_from_body(body: Any) -> tuple[int | None, int | None]:
    """(prompt, completion) tokens a non-streamed response reports."""
    if not isinstance(body, dict):
        return None, None
    usage = body.get("usage")
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        if isinstance(prompt, int) and "input_tokens" in usage:
            # Anthropic counts cached prompt tokens apart from input_tokens.
            prompt += sum(
                v for k in _CACHE_TOKEN_FIELDS if isinstance(v := usage.get(k), int)
            )
        completion = usage.get("completion_tokens", usage.get("output_tokens"))
        if isinstance(prompt, int) or isinstance(completion, int):
            return (
                prompt if isinstance(prompt, int) else None,
                completion if isinstance(completion, int) else None,
            )
    prompt, completion = body.get("prompt_eval_count"), body.get("eval_count")
    if isinstance(prompt, int) or isinstance(completion, int):
        return (
            prompt if isinstance(prompt, int) else None,
            completion if isinstance(completion, int) else None,
        )
    return None, None


_CACHE_TOKEN_FIELDS = ("cache_creation_input_tokens", "cache_read_input_tokens")
_CACHE_TOKEN_RES = tuple(
    re.compile(rb'"' + f.encode() + rb'"\s*:\s*(\d+)') for f in _CACHE_TOKEN_FIELDS
)
_INPUT_TOKENS_RE = re.compile(rb'"input_tokens"\s*:\s*(\d+)')
_OUTPUT_TOKENS_RE = re.compile(rb'"output_tokens"\s*:\s*(\d+)')
# Where an Anthropic Messages stream's text starts (its time to first token).
CONTENT_DELTA = b"content_block_delta"


def usage_from_messages_stream(
    head: bytes, tail: bytes
) -> tuple[int | None, int | None]:
    """(prompt, completion) tokens of an Anthropic Messages stream: input
    tokens (and cached ones) are in its first event, ``message_start``;
    output tokens in its last, ``message_delta``. Read with the byte
    patterns, never by decoding every event."""

    def first(pattern: re.Pattern[bytes], data: bytes) -> int | None:
        m = pattern.search(data)
        return int(m.group(1)) if m else None

    prompt = first(_INPUT_TOKENS_RE, head)
    if prompt is not None:
        prompt += sum(first(r, head) or 0 for r in _CACHE_TOKEN_RES)
    found = _OUTPUT_TOKENS_RE.findall(tail)
    completion = int(found[-1]) if found else None
    if prompt is None:
        # A message_delta may restate the input count.
        prompt = first(_INPUT_TOKENS_RE, tail)
    return prompt, completion


def usage_from_tail(tail: bytes) -> tuple[int | None, int | None]:
    """(prompt, completion) tokens from a stream's last chunks, if reported.

    OpenAI-style streams carry usage only when the client asked for it
    (``stream_options.include_usage``); Ollama's final chunk always does.
    """

    def last(patterns: Iterable[re.Pattern[bytes]]) -> int | None:
        for pattern in patterns:
            matches = pattern.findall(tail)
            if matches:
                return int(matches[-1])
        return None

    return last(_PROMPT_TOKEN_RES), last(_COMPLETION_TOKEN_RES)


def ask_stream_usage(body: dict[str, Any], provider: Provider) -> bool:
    """Ask a cloud provider to end an OpenAI-style stream with its usage, so
    the request can be costed. True when the client did not ask for it
    itself, and the usage-only chunk should be kept from the client."""
    if not provider.is_cloud:
        return False
    options = body.get("stream_options")
    if isinstance(options, dict) and options.get("include_usage"):
        return False
    body["stream_options"] = {
        **(options if isinstance(options, dict) else {}),
        "include_usage": True,
    }
    return True


def _is_usage_only_event(event: bytes) -> bool:
    """True for the SSE event ``include_usage`` adds: no choices, just usage."""
    data = b"".join(
        line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")
    )
    if not data.startswith(b"{") or b'"usage"' not in data:
        return False
    try:
        obj = json.loads(data)
    except ValueError:
        return False
    return (
        isinstance(obj, dict)
        and obj.get("choices") == []
        and isinstance(obj.get("usage"), dict)
    )


# The blank line that ends an SSE event, with LF or CRLF line endings.
_EVENT_END_RE = re.compile(rb"\r?\n\r?\n")


def _take_reservation(request: Request) -> Reservation | None:
    """The request's spend reservation, which only its first log entry after
    routing (the one for the request itself) settles."""
    held = getattr(request.state, RESERVATION_STATE, None)
    setattr(request.state, RESERVATION_STATE, None)
    return held if isinstance(held, Reservation) else None


def _take_token_reservation(request: Request) -> TokenReservation | None:
    """The request's token reservation, settled by its first successful
    log entry (a failed attempt before a failover leaves it held)."""
    held = getattr(request.state, TOKEN_RESERVATION_STATE, None)
    setattr(request.state, TOKEN_RESERVATION_STATE, None)
    return held if isinstance(held, TokenReservation) else None


class _UsageChunkFilter:
    """Drops the usage-only event from an SSE byte stream. Chunks need not
    line up with events; whole events are passed on as they complete."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, chunk: bytes) -> bytes:
        self._buf += chunk
        out: list[bytes] = []
        while True:
            m = _EVENT_END_RE.search(self._buf)
            if m is None:
                break
            event, self._buf = self._buf[: m.end()], self._buf[m.end() :]
            if not _is_usage_only_event(event.replace(b"\r", b"")):
                out.append(event)
        return b"".join(out)

    def flush(self) -> bytes:
        rest, self._buf = self._buf, b""
        return b"" if _is_usage_only_event(rest.replace(b"\r", b"")) else rest


def _requested_max_tokens(body: Any) -> int | None:
    """The output-token limit a request asked for; -1 for "no limit"."""
    if not isinstance(body, dict):
        return None
    options = body.get("options")
    values = [body.get(k) for k in _MAX_TOKEN_FIELDS]
    if isinstance(options, dict):
        values.append(options.get("num_predict"))
    limits = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    if not limits:
        return None
    if any(v < 0 for v in limits):
        return -1  # Ollama's num_predict -1: generate until the model stops
    return max(limits)


def _timeout_from_request(error_detail: str | None, request_body: Any) -> bool:
    """A read timeout on a request that asked for a very long answer.

    The backend was busy generating what it was asked for; that says
    nothing about its health, and counting it would let any client trip a
    provider's circuit breaker on purpose.
    """
    return (error_detail or "").startswith("ReadTimeout") and long_answer_timeout(
        request_body
    )


def long_answer_timeout(request_body: Any) -> bool:
    """The request asked for so long an answer that a read timeout is its own."""
    limit = _requested_max_tokens(request_body)
    if limit is None:
        return False
    return limit < 0 or limit > settings.circuit_timeout_max_tokens


def _is_provider_failure(error_detail: str | None) -> bool:
    m = _STATUS_RE.match(error_detail or "")
    if not m:
        return True  # transport error, timeout, or unknown
    code = int(m.group(1))
    return code >= 500 or code in _PROVIDER_FAULT_4XX


def _tps_from_body(body: Any, duration_ms: float) -> float | None:
    """Generation speed reported in a non-streamed response, if any."""
    if not isinstance(body, dict):
        return None
    count, dur = body.get("eval_count"), body.get("eval_duration")
    if isinstance(count, int) and isinstance(dur, int) and dur > 0:
        return count / (dur / 1e9)
    timings = body.get("timings")
    if isinstance(timings, dict):
        pps = timings.get("predicted_per_second")
        if isinstance(pps, (int, float)) and pps > 0:
            return float(pps)
    usage = body.get("usage")
    if isinstance(usage, dict):
        tokens = usage.get("completion_tokens")
        if isinstance(tokens, int) and tokens > 0 and duration_ms > 0:
            return tokens / (duration_ms / 1000)
    return None


def _tps_from_tail(tail: bytes, gen_ms: float) -> float | None:
    """Generation speed from the last chunks of a stream, if reported."""
    count = _EVAL_COUNT_RE.search(tail)
    dur = _EVAL_DURATION_RE.search(tail)
    if count and dur and int(dur.group(1)) > 0:
        return int(count.group(1)) / (int(dur.group(1)) / 1e9)
    pps = _PREDICTED_PER_SECOND_RE.search(tail)
    if pps:
        try:
            v = float(pps.group(1))
            if v > 0:
                return v
        except ValueError:
            pass
    tokens = _COMPLETION_TOKENS_RE.search(tail)
    if tokens and gen_ms > 0:
        return int(tokens.group(1)) / (gen_ms / 1000)
    return None


def _record_outcome(
    provider: Provider | None,
    model: str | None,
    *,
    status: str,
    error_detail: str | None,
    endpoint: str | None = None,
    ttft_ms: float | None = None,
    tokens_per_second: float | None = None,
    duration_ms: float | None = None,
    request_body: Any = None,
    prompt_tokens_per_second: float | None = None,
) -> None:
    stats = _stats
    if stats is None or provider is None or provider.id is None or not model:
        return
    if status == STATUS_CANCELLED:
        return  # the client went away; says nothing about the provider
    ok = status == "ok"
    if not ok and not _is_provider_failure(error_detail):
        return  # the client's request was bad; says nothing about the provider
    if not ok and _timeout_from_request(error_detail, request_body):
        return
    stats.record_request(
        provider.id,
        model,
        ok=ok,
        endpoint_class=endpoint_class(endpoint),
        ttft_ms=ttft_ms,
        tokens_per_second=tokens_per_second,
        duration_ms=duration_ms,
    )
    if ok and prompt_tokens_per_second:
        stats.record_prompt_speed(provider.id, model, prompt_tokens_per_second)


def _prompt_tps_from_body(body: Any) -> float | None:
    """Prompt processing speed reported in a non-streamed response, if any:
    Ollama's ``prompt_eval_count`` over ``prompt_eval_duration``, or
    llama.cpp's ``timings``."""
    if not isinstance(body, dict):
        return None
    count, dur = body.get("prompt_eval_count"), body.get("prompt_eval_duration")
    if isinstance(count, int) and isinstance(dur, int) and count > 0 and dur > 0:
        return count / (dur / 1e9)
    timings = body.get("timings")
    if isinstance(timings, dict):
        pps = timings.get("prompt_per_second")
        if isinstance(pps, (int, float)) and pps > 0:
            return float(pps)
        n, ms = timings.get("prompt_n"), timings.get("prompt_ms")
        if isinstance(n, int) and isinstance(ms, (int, float)) and n > 0 and ms > 0:
            return n / (ms / 1000)
    return None


def _prompt_tps_from_tail(tail: bytes) -> float | None:
    """Prompt processing speed from the last chunks of a stream, if reported."""
    count = _PROMPT_EVAL_COUNT_RE.search(tail)
    dur = _PROMPT_EVAL_DURATION_RE.search(tail)
    if count and dur and int(count.group(1)) > 0 and int(dur.group(1)) > 0:
        return int(count.group(1)) / (int(dur.group(1)) / 1e9)
    pps = _PROMPT_PER_SECOND_RE.search(tail)
    if pps:
        try:
            v = float(pps.group(1))
        except ValueError:
            return None
        return v if v > 0 else None
    return None


def refusal_worth_logging(request: Request, status_code: int) -> bool:
    """Whether an API refusal goes to the request log: 400, 401 and 403
    always, 404 and 405 only with an API key, so scanners probing random
    paths cannot fill the log."""
    if status_code in (404, 405):
        return getattr(request.state, "api_key_id", None) is not None
    return status_code in (400, 401, 403)


def _raw_body_size(request: Request) -> int | None:
    """Bytes the client sent: the body Starlette already read (and cached),
    else the Content-Length header."""
    body = getattr(request, "_body", None)
    if isinstance(body, bytes):
        return len(body)
    length = request.headers.get("content-length", "")
    return int(length) if length.isdigit() else None


async def _measure(kwargs: dict[str, Any]) -> None:
    """Fill a queued row's body sizes, serialising large bodies in a worker
    thread so the log writer never holds the event loop on one."""
    response_body = kwargs.get("response_body")
    if response_body is not None and not kwargs.get("response_size"):
        kwargs["response_size"] = await json_size(response_body)
    request_body = kwargs.get("request_body")
    if (
        kwargs.get("request_size") is None
        and kwargs.get("request") is None
        and request_body is not None
    ):
        kwargs["request_size"] = await json_size(request_body)


def _payload_size(body: Any) -> int:
    """Approximate size of a JSON body in bytes, for bodies the router has
    only as parsed JSON (responses, internal requests). Small bodies only:
    callers measure large ones with :func:`json_io.json_size` first."""
    try:
        return len(json.dumps(body).encode())
    except Exception:
        return 0


# How deep _request_meta_summary looks into a body; real requests are shallow.
_MAX_WALK_DEPTH = 64


def _request_meta_summary(body: Any) -> str | None:
    if body is None:
        return None
    if not isinstance(body, (dict, list)):
        return None

    flags = {
        "images": False,
        "attachments": False,
        "audio": False,
        "tools": False,
    }
    counts = {"messages": 0, "items": 0, "questions": 0}
    stream = None

    if isinstance(body, dict):
        if isinstance(body.get("messages"), list):
            counts["messages"] = len(body["messages"])
        if isinstance(body.get("questions"), dict):
            counts["questions"] = len(body["questions"])
        if isinstance(body.get("input"), list):
            counts["items"] = len(body["input"])
        elif body.get("input") is not None:
            counts["items"] = 1
        if "stream" in body:
            stream = bool(body.get("stream"))

    def walk(node: Any, depth: int = 0) -> None:
        if depth >= _MAX_WALK_DEPTH:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                lk = str(k).lower()
                if "image" in lk:
                    flags["images"] = True
                if lk in {"attachments", "files", "file"}:
                    flags["attachments"] = True
                if "audio" in lk or "voice" in lk:
                    flags["audio"] = True
                if lk in {"tools", "tool_calls"}:
                    flags["tools"] = True
                walk(v, depth + 1)
        elif isinstance(node, list):
            for item in node:
                walk(item, depth + 1)

    walk(body)
    parts: list[str] = []
    if counts["messages"]:
        parts.append(f"messages={counts['messages']}")
    if counts["questions"]:
        parts.append(f"questions={counts['questions']}")
    if counts["items"]:
        parts.append(f"input_items={counts['items']}")
    if stream is not None:
        parts.append(f"stream={str(stream).lower()}")
    for k in ("images", "attachments", "audio", "tools"):
        if flags[k]:
            parts.append(k)
    if isinstance(body, dict):
        if body.get("pull_api"):
            parts.append(f"pull_api={body.get('pull_api')}")
        if body.get("benchmark_api"):
            parts.append(f"benchmark_api={body.get('benchmark_api')}")

    if not parts:
        return None
    s = ", ".join(parts)
    return s[:240]


async def log_request(
    db: Database,
    *,
    provider: Provider | None,
    protocol: str,
    endpoint: str,
    request: Request | None = None,
    source_ip: str | None = None,
    model: str | None,
    request_body: Any = None,
    response_size: int = 0,
    duration_ms: float,
    streamed: bool = False,
    status: str = "ok",
    error_detail: str | None = None,
    response_body: Any = None,
    routed_model: str | None = None,
    sample: bool = False,
    ttfb_ms: float | None = None,
    router_ms: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    api_key_id: int | None = None,
    request_meta: str | None = None,
    spend_reservation: Reservation | None = None,
    request_size: int | None = None,
    user_id: int | None = None,
    token_reservation: TokenReservation | None = None,
) -> None:
    """Write one request to the log.

    *response_body* (non-streamed responses) is measured here instead of in
    the handler, so serialising it again never delays the response.
    *sample* also feeds the outcome to the routing stats under *routed_model*.
    *request_meta* replaces the summary worked out from *request_body*.
    *spend_reservation* (from the spend cap) is swapped for the actual cost.
    *request_size* is the raw body length; without it (and without
    *request*) *request_body* is measured.

    A successful priced cloud request whose response reports no usage is
    charged an estimate from *request_body* rather than nothing.
    """
    # Measured here, off the event loop when large, so _build_entry won't.
    if response_body is not None and not response_size:
        response_size = await json_size(response_body)
    if request_size is None and request is None and request_body is not None:
        request_size = await json_size(request_body)
    await db.save_request_log(
        _build_entry(
            db,
            provider=provider,
            protocol=protocol,
            endpoint=endpoint,
            request=request,
            source_ip=source_ip,
            model=model,
            request_body=request_body,
            response_size=response_size,
            duration_ms=duration_ms,
            streamed=streamed,
            status=status,
            error_detail=error_detail,
            response_body=response_body,
            routed_model=routed_model,
            sample=sample,
            ttfb_ms=ttfb_ms,
            router_ms=router_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            api_key_id=api_key_id,
            request_meta=request_meta,
            spend_reservation=spend_reservation,
            request_size=request_size,
            user_id=user_id,
            token_reservation=token_reservation,
        )
    )


def _build_entry(
    db: Database,
    *,
    provider: Provider | None,
    protocol: str,
    endpoint: str,
    request: Request | None = None,
    source_ip: str | None = None,
    model: str | None,
    request_body: Any = None,
    response_size: int = 0,
    duration_ms: float,
    streamed: bool = False,
    status: str = "ok",
    error_detail: str | None = None,
    response_body: Any = None,
    routed_model: str | None = None,
    sample: bool = False,
    ttfb_ms: float | None = None,
    router_ms: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    api_key_id: int | None = None,
    request_meta: str | None = None,
    spend_reservation: Reservation | None = None,
    request_size: int | None = None,
    user_id: int | None = None,
    token_reservation: TokenReservation | None = None,
) -> RequestLog:
    """The log row for one request (see log_request); records its outcome
    and settles its spend on the way."""
    if response_body is not None and not response_size:
        response_size = _payload_size(response_body)
    if sample:
        _record_outcome(
            provider,
            routed_model or model,
            status=status,
            error_detail=error_detail,
            endpoint=endpoint,
            tokens_per_second=(
                _tps_from_body(response_body, duration_ms) if status == "ok" else None
            ),
            duration_ms=duration_ms,
            request_body=request_body,
            prompt_tokens_per_second=(
                _prompt_tps_from_body(response_body) if status == "ok" else None
            ),
        )
    ip = source_ip or (client_ip(request) if request else "internal")
    if api_key_id is None and request is not None:
        api_key_id = getattr(request.state, "api_key_id", None)
    if user_id is None and request is not None:
        user_id = getattr(request.state, "quota_user_id", None)
    if spend_reservation is None and request is not None:
        spend_reservation = _take_reservation(request)
    if token_reservation is None and request is not None and status != "error":
        token_reservation = _take_token_reservation(request)
    if request_size is None and request is not None:
        request_size = _raw_body_size(request)
    if request_size is None:
        request_size = _payload_size(request_body)
    if prompt_tokens is None and completion_tokens is None:
        prompt_tokens, completion_tokens = usage_from_body(response_body)
    cost = None
    price = None
    if _pricer is not None and provider is not None and provider.id is not None:
        price = _pricer(provider.id, routed_model or model or "")
    if price is not None:
        if prompt_tokens is not None or completion_tokens is not None:
            cost = price.cost(prompt_tokens, completion_tokens)
        elif (
            status == "ok"
            and provider is not None
            and provider.is_cloud
            and normalize_endpoint(endpoint) not in UNMETERED
        ):
            if spend_reservation is not None:
                cost = spend_reservation.amount
            else:
                cost = price.cost(
                    *estimate_tokens(
                        request_body, settings.spend_estimate_completion_tokens
                    )
                )
    tracker = tracker_for(db)
    charge = cost or 0.0
    if spend_reservation is not None:
        if spend_reservation.charged:
            charge = 0.0
        tracker.settle(spend_reservation, None)  # released; charged below
    tokens = (
        None
        if prompt_tokens is None and completion_tokens is None
        else (prompt_tokens or 0) + (completion_tokens or 0)
    )
    if token_reservation is not None:
        token_reservation.release()
        if tokens is None and status in ("ok", STATUS_CANCELLED):
            # The response reported no usage (or was stopped before its
            # usage arrived): count the estimate.
            tokens = token_reservation.tokens
    if charge or tokens:
        tracker.add(api_key_id, charge, user_id=user_id, tokens=tokens or 0)
    return RequestLog(
        provider_id=provider.id if provider else None,
        provider_name=provider.name if provider else None,
        protocol=protocol,
        endpoint=endpoint,
        source_ip=ip,
        model=model,
        routed_model=routed_model if routed_model != model else None,
        request_size=request_size,
        response_size=response_size,
        request_meta=request_meta or _request_meta_summary(request_body),
        duration_ms=duration_ms,
        ttfb_ms=ttfb_ms,
        router_ms=router_ms,
        status=status,
        streamed=streamed,
        error_detail=error_detail,
        locality=provider.locality if provider else None,
        api_key_id=api_key_id,
        user_id=user_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
    )


def log_request_background(
    db: Database, *, dispatched_at: float | None = None, **kwargs: Any
) -> None:
    """Log after the response is sent; the handler does not wait for it.

    *dispatched_at* is when the request went to the backend. Handlers that
    log as soon as the backend answers can omit it: it is then worked out
    from *duration_ms*.
    """
    kwargs.setdefault("sample", True)
    request = kwargs.get("request")
    if request is not None:
        policy = getattr(request.state, "decision_policy", None)
        if policy and kwargs.get("request_meta") is None:
            # What the key's decision policy did, and how long it took.
            summary = _request_meta_summary(kwargs.get("request_body"))
            kwargs["request_meta"] = (
                f"{policy}; {summary}" if summary else str(policy)
            )[:240]
        # Resolve what is needed now; the request object is done after.
        kwargs["source_ip"] = kwargs.get("source_ip") or client_ip(request)
        if kwargs.get("api_key_id") is None:
            kwargs["api_key_id"] = getattr(request.state, "api_key_id", None)
        if kwargs.get("user_id") is None:
            kwargs["user_id"] = getattr(request.state, "quota_user_id", None)
        # Holds handed to this entry are the writer's to settle now; the end
        # of the request must not release them before it does.
        kept = getattr(request.state, EXTRA_RESERVATIONS_STATE, None)
        if isinstance(kept, list):
            for name in ("token_reservation", "spend_reservation"):
                held = kwargs.get(name)
                if held is not None and held in kept:
                    kept.remove(held)
        if kwargs.get("spend_reservation") is None:
            kwargs["spend_reservation"] = _take_reservation(request)
        if kwargs.get("token_reservation") is None and kwargs.get("status") != "error":
            kwargs["token_reservation"] = _take_token_reservation(request)
        if kwargs.get("router_ms") is None:
            kwargs["router_ms"] = _router_ms(
                request, dispatched_at, kwargs.get("duration_ms", 0.0)
            )
        if kwargs.get("request_size") is None:
            kwargs["request_size"] = _raw_body_size(request)
        kwargs["request"] = None
    _writer().put(db, kwargs)


# The log writer's queue bound; past it rows are dropped, not buffered.
QUEUE_MAX = 10_000
# A batch is written when it has this many rows or is this old.
BATCH_ROWS = 200
BATCH_SECONDS = 0.1


class _LogWriter:
    """One task that writes queued log rows in batches.

    Handlers only enqueue, so a burst of requests costs one insert per
    batch instead of a task and a transaction per request. The queue is
    bounded: when the database falls this far behind, rows are dropped
    (and counted) rather than held in memory.
    """

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[tuple[Database, dict[str, Any]]] = asyncio.Queue(
            maxsize=QUEUE_MAX
        )
        self._wake = asyncio.Event()
        self._flushing = 0
        self._task = self.loop.create_task(self._run(), name="request-log-writer")

    def put(self, db: Database, kwargs: dict[str, Any]) -> None:
        try:
            self._queue.put_nowait((db, kwargs))
        except asyncio.QueueFull:
            metrics.count_request_log_dropped()
            dropped = metrics.request_log_dropped_total()
            if dropped == 1 or dropped % 1000 == 0:
                logger.warning("Request log writer is behind; %d rows dropped", dropped)
            _charge_estimate(db, kwargs)
            return
        self._wake.set()

    async def flush(self) -> None:
        """Wait until every row queued so far is written."""
        self._flushing += 1
        self._wake.set()
        try:
            await self._queue.join()
        finally:
            self._flushing -= 1

    async def stop(self) -> None:
        await self.flush()
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            try:
                await self._write(batch)
            except Exception:
                logger.exception("Could not write %d request log rows", len(batch))
            finally:
                for _ in batch:
                    self._queue.task_done()

    async def _collect(self) -> list[tuple[Database, dict[str, Any]]]:
        batch = [await self._queue.get()]
        deadline = self.loop.time() + BATCH_SECONDS
        while len(batch) < BATCH_ROWS:
            try:
                batch.append(self._queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - self.loop.time()
            if remaining <= 0 or self._flushing:
                break
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), remaining)
            except TimeoutError:
                break
        return batch

    async def _write(self, batch: list[tuple[Database, dict[str, Any]]]) -> None:
        by_db: dict[Database, list[RequestLog]] = {}
        for db, kwargs in batch:
            try:
                await _measure(kwargs)
                by_db.setdefault(db, []).append(_build_entry(db, **kwargs))
            except Exception:
                logger.exception("Could not build a request log row")
                _charge_estimate(db, kwargs)
        for db, entries in by_db.items():
            await db.save_request_logs(entries)


def _charge_estimate(db: Database, kwargs: dict[str, Any]) -> None:
    """Settle the spend reservation of a row that will not be logged at its
    estimate, so the cap still counts the request and the hold is freed.
    A no-op when the reservation was already settled. A token hold is
    counted at its estimate the same way (unless the row was a failure) and
    freed."""
    tracker = tracker_for(db)
    held = kwargs.get("spend_reservation")
    if isinstance(held, Reservation):
        tracker.settle(held, held.amount)
    tokens = kwargs.get("token_reservation")
    if isinstance(tokens, TokenReservation) and not tokens.released:
        tokens.release()
        if kwargs.get("status", "ok") != "error":
            tracker.add(
                kwargs.get("api_key_id"),
                0.0,
                user_id=kwargs.get("user_id"),
                tokens=tokens.tokens,
            )


_log_writer: _LogWriter | None = None


def _writer() -> _LogWriter:
    """The writer for the running event loop, started on first use."""
    global _log_writer
    loop = asyncio.get_running_loop()
    if _log_writer is None or _log_writer.loop is not loop:
        _log_writer = _LogWriter()
    return _log_writer


def start_log_writer() -> None:
    """Start the request log writer (at start-up, before requests arrive)."""
    _writer()


async def flush_request_log() -> None:
    """Wait for queued request log rows to be written."""
    writer = _log_writer
    if writer is not None and writer.loop is asyncio.get_running_loop():
        await writer.flush()


async def stop_log_writer() -> None:
    """Write what is queued and stop the writer (shutdown)."""
    global _log_writer
    writer = _log_writer
    if writer is not None and writer.loop is asyncio.get_running_loop():
        await writer.stop()
    _log_writer = None


on_drain(flush_request_log)


def _router_ms(
    request: Request, dispatched_at: float | None, duration_ms: float
) -> float | None:
    """Time from arrival at the router to dispatch, or None if unstamped."""
    arrived = received_at(request.scope)
    if arrived is None:
        return None
    if dispatched_at is None:
        dispatched_at = time.monotonic() - duration_ms / 1000
    return max(0.0, (dispatched_at - arrived) * 1000)


class StreamLogger:
    """Wraps an async byte iterator to measure total response size and duration."""

    def __init__(
        self,
        inner: AsyncIterator[bytes],
        *,
        db: Database,
        provider: Provider,
        protocol: str,
        endpoint: str,
        request: Request,
        model: str | None,
        request_body: Any,
        start_time: float,
        routed_model: str | None = None,
        hide_usage: bool = False,
    ):
        self._inner = inner
        self._db = db
        self._provider = provider
        self._protocol = protocol
        self._endpoint = endpoint
        self._request = request
        self._model = model
        self._request_body = request_body
        self._start = start_time
        self._routed_model = routed_model
        self._total_bytes = 0
        self._first_chunk_at: float | None = None
        self._tail: deque[bytes] = deque(maxlen=_TAIL_CHUNKS)
        # An Anthropic Messages stream reports input tokens in its first
        # event and starts its text at the first content delta.
        self._messages = endpoint.startswith(MESSAGES_PATH)
        self._head = b""
        self._first_content_at: float | None = None
        # Keep the usage-only event the router asked for from the client;
        # it is still read for token counts (see ask_stream_usage).
        self._filter = _UsageChunkFilter() if hide_usage else None

    async def __aiter__(self) -> AsyncGenerator[bytes]:
        status = "ok"
        error_detail = None
        try:
            async for chunk in self._inner:
                if self._first_chunk_at is None:
                    self._first_chunk_at = time.monotonic()
                self._total_bytes += len(chunk)
                self._tail.append(chunk)
                if self._messages:
                    if len(self._head) < _HEAD_BYTES:
                        self._head += chunk[: _HEAD_BYTES - len(self._head)]
                    if self._first_content_at is None and CONTENT_DELTA in chunk:
                        self._first_content_at = time.monotonic()
                if self._filter is None:
                    yield chunk
                    continue
                out = self._filter.feed(chunk)
                if out:
                    yield out
            if self._filter is not None:
                rest = self._filter.flush()
                if rest:
                    yield rest
        except asyncio.CancelledError, GeneratorExit:
            # The client disconnected before the stream finished.
            status = STATUS_CANCELLED
            error_detail = "client disconnected before the response finished"
            raise
        except Exception as exc:
            status = "error"
            if isinstance(exc, httpx.HTTPError):
                error_detail = describe_httpx_error(exc)[:500]
                logger.error(
                    "Upstream streaming failure on %s (model=%r, provider=%s): %s",
                    self._endpoint,
                    self._model,
                    self._provider.name,
                    describe_httpx_error(exc),
                )
            else:
                error_detail = str(exc)[:500]
            raise
        finally:
            ended = time.monotonic()
            duration = (ended - self._start) * 1000
            ttft_ms = None
            tps = None
            prompt_tps = None
            tail = b"".join(self._tail)
            if self._messages:
                prompt_tokens, completion_tokens = usage_from_messages_stream(
                    self._head, tail
                )
            else:
                prompt_tokens, completion_tokens = usage_from_tail(tail)
            first_token_at = (
                self._first_content_at if self._messages else self._first_chunk_at
            )
            if first_token_at is not None and self._first_chunk_at is not None:
                ttft_ms = (first_token_at - self._start) * 1000
                if status == "ok":
                    tps = _tps_from_tail(tail, (ended - self._first_chunk_at) * 1000)
                    prompt_tps = _prompt_tps_from_tail(tail)
            _record_outcome(
                self._provider,
                self._routed_model or self._model,
                status=status,
                error_detail=error_detail,
                endpoint=self._endpoint,
                ttft_ms=ttft_ms,
                tokens_per_second=tps,
                duration_ms=duration,
                request_body=self._request_body,
                prompt_tokens_per_second=prompt_tps,
            )
            try:
                log_request_background(
                    self._db,
                    provider=self._provider,
                    protocol=self._protocol,
                    endpoint=self._endpoint,
                    request=self._request,
                    model=self._model,
                    request_body=self._request_body,
                    response_size=self._total_bytes,
                    duration_ms=duration,
                    streamed=True,
                    status=status,
                    error_detail=error_detail,
                    sample=False,
                    ttfb_ms=ttft_ms,
                    dispatched_at=self._start,
                    routed_model=self._routed_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            except Exception:
                logger.exception("Could not schedule request log write")


async def stream_response(logged: StreamLogger, media_type: str) -> Response:
    """Start *logged* and answer with it as a stream.

    The first chunk is awaited before the response begins. If the upstream
    refuses the request, the client gets that error as a normal HTTP reply
    instead of a 200 whose body stops short (which clients report as a
    transfer-length error).
    """
    try:
        first, stream = await prime_stream(logged)
    except httpx.HTTPStatusError as exc:
        return forward_upstream_http_error(exc)
    return stream_body(first, stream, media_type)


async def prime_stream(
    logged: StreamLogger,
) -> tuple[bytes | None, AsyncGenerator[bytes] | None]:
    """Start *logged* and wait for its first chunk, before anything reaches
    the client. Returns the chunk and the rest of the stream, or two Nones
    for an empty stream. A failure before the first chunk is raised (and
    already logged), so the caller may answer it or try another provider."""
    stream = logged.__aiter__()
    try:
        first = await stream.__anext__()
    except StopAsyncIteration:
        return None, None
    except BaseException:
        await stream.aclose()
        raise
    return first, stream


def stream_body(
    first: bytes | None,
    stream: AsyncGenerator[bytes] | None,
    media_type: str,
    on_close: Callable[[], None] | None = None,
) -> Response:
    """The response for a stream :func:`prime_stream` started. *on_close*
    runs once the body has been sent or abandoned."""
    if first is None or stream is None:
        if on_close is not None:
            on_close()
        return StreamingResponse(iter(()), media_type=media_type)
    rest = stream

    async def chunks() -> AsyncIterator[bytes]:
        try:
            yield first
            async for chunk in rest:
                yield chunk
        except DeadlineExceeded:
            # Already logged as the request's error; end the body rather than
            # abort the connection.
            logger.warning("Stream ended at the request deadline")
        finally:
            try:
                await rest.aclose()
            finally:
                if on_close is not None:
                    on_close()

    return StreamingResponse(chunks(), media_type=media_type)
