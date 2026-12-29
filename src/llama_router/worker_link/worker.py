"""Worker side: dial out to a hub and serve the jobs it sends.

The worker holds a single outbound WebSocket to the hub, announces which
protocols it serves, and replays each relayed HTTP request against a local
upstream (by default this router's own Ollama and llama.cpp APIs). It
reconnects forever with capped exponential backoff and jitter.

Only an allowlist of inference and model-listing endpoints is served. Model
pulls and deletes are refused unless ``worker_allow_admin`` is set.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import unquote

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.http11 import Response

from .. import __version__, router_identity
from ..model_listing import hub_listing_digest
from ..models import ProviderStatus
from ..provider_secrets import ApiKeyUnavailableError, decrypt_setting, encrypt_setting
from . import protocol as p
from .relay import RELAY_HEADER, relay_token

logger = logging.getLogger(__name__)

_READ_PATHS = {
    ("GET", "/api/version"),
    ("GET", "/api/tags"),
    ("GET", "/api/ps"),
    ("POST", "/api/show"),
    ("GET", "/v1/models"),
    ("GET", "/health"),
    ("GET", "/props"),
    ("GET", "/v1/audio/voices"),
}
_INFERENCE_PATHS = {
    ("POST", path)
    for path in (
        "/api/chat",
        "/api/generate",
        "/api/embed",
        "/api/embeddings",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        # Reranking and its aliases.
        "/v1/rerank",
        "/rerank",
        "/v1/reranking",
        "/reranking",
        "/v2/rerank",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/audio/speech",
        "/v1/audio/transcriptions",
        # Decision questions (Jev's routes and their aliases).
        "/v1/decisions",
        "/decisions",
        "/v1/systemone",
        "/systemone",
    )
}
_ADMIN_PATHS = {("POST", "/api/pull"), ("DELETE", "/api/delete")}

_MAX_REQUEST_BODY = 64 * 1024 * 1024
# Jobs accepted at once (running or waiting for a slot), per unit of
# max_concurrency. The hub never sends more than max_concurrency at a time,
# so only a misbehaving hub reaches this.
_PENDING_FACTOR = 4
_HTTP_TIMEOUT = httpx.Timeout(15.0, read=1800.0)
_BACKOFF_MAX = 60.0
_REJECTED_RETRY = 300.0
_REPLACED_RETRY = 30.0
_STABLE_SESSION = 30.0
# How often a worker that shares providers individually checks for changes.
_CATALOG_INTERVAL = 15.0

# Hub refreshes answered at once; one past this is answered without a check.
_MAX_REFRESHES = 32

CatalogSource = Callable[[], Awaitable[list[dict[str, Any]]]]
# A digest of the models listed to the hub; None: not known yet.
DigestSource = Callable[[], Awaitable[str | None]]
# Checks one provider again (its id here), or all the hub may use.
Refresher = Callable[[int | None], Awaitable[None]]


def path_allowed(method: str, raw_path: str, allow_admin: bool) -> bool:
    raw = raw_path.split("?", 1)[0]
    # Match what the upstream will see once it decodes the path. Encoded
    # slashes and anything still escaped after one decode (``%252F``) could
    # be read differently there, so they are refused outright.
    if "%2f" in raw.lower() or "%5c" in raw.lower():
        return False
    path = unquote(raw)
    if "%" in path or "\\" in path or "?" in path or "#" in path:
        return False
    if not path.startswith("/") or "//" in path:
        return False
    if any(seg in (".", "..") for seg in path.split("/")):
        return False
    if path.startswith("/v1/models/") and method == "GET":
        return True
    key = (method.upper(), path)
    if key in _READ_PATHS or key in _INFERENCE_PATHS:
        return True
    return allow_admin and key in _ADMIN_PATHS


class _Job:
    __slots__ = (
        "body",
        "body_done",
        "body_size",
        "buffered",
        "id",
        "meta",
        "over_budget",
        "task",
    )

    def __init__(self, req_id: int, meta: dict[str, Any]) -> None:
        self.id = req_id
        self.meta = meta
        self.body: list[bytes] = []
        self.body_size = 0
        # Bytes of ``body`` counted toward the worker's in-flight budget.
        self.buffered = 0
        # The body would have taken the worker over its budget; refused.
        self.over_budget = False
        self.body_done = asyncio.Event()
        self.task: asyncio.Task[None] | None = None


_WRONG_ENDPOINT = (
    "this URL has no worker endpoint; point it at the hub's Ollama API port, "
    "or set LLAMA_ROUTER_API_ON_DASHBOARD_PORT=true on the hub, or route "
    f"{p.WS_PATH} to that port (with WebSocket upgrades) in its reverse proxy"
)


def refusal_reason(response: Response) -> tuple[bool, str]:
    """Explain an HTTP reply to the WebSocket upgrade.

    Returns whether to treat it as a rejection (slow retry) and the message to
    show. A hub marks its own refusals with :data:`protocol.HUB_HEADER`; a 403
    without it usually means the URL reaches a port with no worker endpoint.
    """
    code = response.status_code
    if response.headers.get(p.HUB_HEADER):
        message = ""
        with contextlib.suppress(ValueError, AttributeError):
            message = str(json.loads(bytes(response.body or b"")).get("error") or "")
        return True, f"hub refused the connection (HTTP {code}): " + (
            message or "no reason given"
        )
    if code == 401:
        return True, (
            "hub rejected the token (HTTP 401); "
            "check the worker token or ask the hub admin for a new one"
        )
    if code == 403:
        # Older hubs refuse a bad token with a bare 403 too.
        return True, (
            "HTTP 403 without a hub's answer: either the token is wrong, or "
            + _WRONG_ENDPOINT
        )
    if code == 404:
        return True, f"HTTP 404: {_WRONG_ENDPOINT}"
    return False, f"hub returned HTTP {code}"


class _RejectedError(Exception):
    pass


class WorkerClient:
    """Maintains the outbound link to one hub."""

    def __init__(
        self,
        *,
        hub_url: str,
        token: str,
        ollama_url: str | None,
        llamacpp_url: str | None,
        max_concurrency: int = 4,
        allow_admin: bool = False,
        upstream_api_key: str = "",
        catalog: CatalogSource | None = None,
        digest: DigestSource | None = None,
        refresh: Refresher | None = None,
        max_body_bytes_in_flight: int = 256 * 1024 * 1024,
        relay_targets: frozenset[str] = frozenset(),
    ) -> None:
        self.hub_url = hub_url
        self._token = token
        self._upstreams = {
            "ollama": (ollama_url or "").rstrip("/") or None,
            "llamacpp": (llamacpp_url or "").rstrip("/") or None,
        }
        self._max_concurrency = max(1, max_concurrency)
        self._allow_admin = allow_admin
        self._upstream_api_key = upstream_api_key.strip()
        # Upstreams that are this router itself (the default 127.0.0.1
        # ports): jobs to them carry the in-process relay token.
        self._relay_targets = relay_targets
        # Set when this worker shares its providers individually.
        self._catalog = catalog
        self._sent_catalog: list[dict[str, Any]] | None = None
        # Tells the hub of model changes when they are shared as one provider.
        self._digest = digest
        self._sent_digest: str | None = None
        self._state_lock = asyncio.Lock()
        self._refresh = refresh
        # Checks running for the hub, by provider, and the replies to come.
        self._refreshing: dict[int | None, asyncio.Task[None]] = {}
        self._refresh_replies: set[asyncio.Task[None]] = set()
        self._http = httpx.AsyncClient(timeout=_HTTP_TIMEOUT)
        self._task: asyncio.Task[None] | None = None
        self._jobs: dict[int, _Job] = {}
        # Request body bytes buffered across all jobs, and the most allowed.
        self._body_bytes = 0
        self._body_budget = max(1, max_body_bytes_in_flight)
        # Replies sent for jobs refused on arrival.
        self._refusals: set[asyncio.Task[None]] = set()
        self._slots = asyncio.Semaphore(self._max_concurrency)
        self._send_lock = asyncio.Lock()
        self._ws: ClientConnection | None = None

        self.state = "idle"
        self.last_error: str | None = None
        self.connected_since: float | None = None
        self.worker_name: str | None = None
        # The hub's router ID; None until welcomed or from an older hub.
        self.hub_router_id: str | None = None
        self.jobs_total = 0
        self.next_retry_at: float | None = None

    # --- public ---

    @property
    def protocols(self) -> list[str]:
        return [t for t in p.TARGETS if self._upstreams.get(t)]

    @property
    def expose(self) -> str:
        return p.EXPOSE_INDIVIDUAL if self._catalog else p.EXPOSE_COMBINED

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "hub_url": self.hub_url,
            "worker_name": self.worker_name,
            "connected_since": self.connected_since,
            "last_error": self.last_error,
            "in_flight": len(self._jobs),
            "jobs_total": self.jobs_total,
            "protocols": self.protocols,
            "next_retry_at": self.next_retry_at,
            "hub_router_id": self.hub_router_id,
            "expose": self.expose,
            "shared_providers": (
                len(self._sent_catalog) if self._sent_catalog is not None else None
            ),
        }

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="worker-link")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self._http.aclose()
        self.state = "stopped"

    # --- connection loop ---

    async def _run(self) -> None:
        backoff = 1.0
        headers = {"Authorization": f"Bearer {self._token}"}
        while True:
            delay: float
            started = time.monotonic()
            self.state = "connecting"
            self.next_retry_at = None
            try:
                async with connect(
                    self.hub_url,
                    additional_headers=headers,
                    open_timeout=15,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=p.MAX_MESSAGE_SIZE,
                    user_agent_header=f"llama-router-worker/{__version__}",
                ) as ws:
                    await self._session(ws)
                self.last_error = "hub closed the connection"
                delay = backoff
            except asyncio.CancelledError:
                raise
            except InvalidStatus as exc:
                rejected, self.last_error = refusal_reason(exc.response)
                if rejected:
                    self.state = "rejected"
                    delay = _REJECTED_RETRY
                else:
                    delay = backoff
            except _RejectedError as exc:
                self.state = "rejected"
                self.last_error = str(exc)
                delay = _REJECTED_RETRY
            except ConnectionClosed as exc:
                rcvd = exc.rcvd
                if rcvd is not None and rcvd.code in (
                    p.CLOSE_UNAUTHORIZED,
                    p.CLOSE_REVOKED,
                ):
                    self.state = "rejected"
                    self.last_error = rcvd.reason or "token revoked by hub"
                    delay = _REJECTED_RETRY
                elif rcvd is not None and rcvd.code == p.CLOSE_REPLACED:
                    self.last_error = (
                        "another worker connected with the same token; "
                        "each machine needs its own token"
                    )
                    delay = _REPLACED_RETRY
                elif rcvd is not None and rcvd.code == p.CLOSE_LOOP:
                    self.state = "rejected"
                    self.last_error = (
                        "the hub is this router (same router ID); a router cannot "
                        "be its own worker"
                    )
                    delay = _REJECTED_RETRY
                elif rcvd is not None and rcvd.code == p.CLOSE_PROTOCOL:
                    self.last_error = f"protocol error: {rcvd.reason}"
                    delay = _REJECTED_RETRY
                else:
                    self.last_error = f"connection lost: {exc}"
                    delay = backoff
            except (TimeoutError, OSError, WebSocketException) as exc:
                self.last_error = (
                    f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                )
                delay = backoff
            except Exception as exc:
                logger.exception("Worker link crashed")
                self.last_error = f"internal error: {exc}"
                delay = backoff
            finally:
                self.connected_since = None
                self._ws = None
                self._cancel_all_jobs()

            if time.monotonic() - started > _STABLE_SESSION:
                backoff = 1.0
            else:
                backoff = min(backoff * 2, _BACKOFF_MAX)
            delay = delay * (0.8 + random.random() * 0.4)  # noqa: S311  # reconnect jitter
            if self.state != "rejected":
                self.state = "backoff"
            self.next_retry_at = time.time() + delay
            logger.warning(
                "Worker link to %s down (%s); retrying in %.0fs",
                self.hub_url,
                self.last_error,
                delay,
            )
            await asyncio.sleep(delay)

    async def _session(self, ws: ClientConnection) -> None:
        self._ws = ws
        await ws.send(
            p.encode_json(
                {
                    "type": "hello",
                    "version": p.PROTOCOL_VERSION,
                    "protocols": self.protocols,
                    "max_concurrency": self._max_concurrency,
                    "software_version": __version__,
                    "router_id": router_identity.router_id(),
                    "expose": self.expose,
                    "features": [p.FEATURE_REFRESH] if self._refresh else [],
                }
            )
        )
        raw = await asyncio.wait_for(ws.recv(), timeout=15)
        if not isinstance(raw, str):
            raise _RejectedError("hub sent binary data before welcome")
        welcome = p.decode_json(raw)
        if welcome.get("type") != "welcome":
            raise _RejectedError(f"unexpected handshake reply {welcome.get('type')!r}")
        self.worker_name = str(welcome.get("worker_name") or "") or None
        hub_rid = router_identity.parse_id(welcome.get("router_id"))
        if hub_rid is not None and hub_rid == router_identity.router_id():
            await ws.close(
                code=p.CLOSE_LOOP, reason="worker and hub are the same router"
            )
            raise _RejectedError(
                "the hub is this router (same router ID); a router cannot "
                "be its own worker"
            )
        self.hub_router_id = hub_rid
        # This router leaves out its remotes that lead back to the hub.
        router_identity.set_hub_id(hub_rid)
        self.state = "connected"
        self.last_error = None
        self.connected_since = time.time()
        logger.info(
            "Worker link connected to %s as %r (protocols=%s)",
            self.hub_url,
            self.worker_name,
            ",".join(self.protocols),
        )

        self._sent_catalog = None
        self._sent_digest = None
        catalog_task = (
            asyncio.create_task(self._state_loop(), name="worker-catalog")
            if self._catalog is not None or self._digest is not None
            else None
        )
        try:
            async for message in ws:
                if isinstance(message, str):
                    self._on_text(p.decode_json(message))
                else:
                    self._on_bytes(message)
        finally:
            if catalog_task is not None:
                catalog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await catalog_task

    async def _send_state(self) -> None:
        """Tell the hub what changed: the providers shared one by one and how
        they are, or that the models of all of them as one are not the same."""
        async with self._state_lock:
            if self._catalog is not None:
                entries = await self._catalog()
                if entries != self._sent_catalog:
                    await self._send_text({"type": "catalog", "providers": entries})
                    self._sent_catalog = entries
            elif self._digest is not None:
                digest = await self._digest()
                if digest is not None and digest != self._sent_digest:
                    await self._send_text({"type": "models", "digest": digest})
                    self._sent_digest = digest

    async def _state_loop(self) -> None:
        while True:
            try:
                await self._send_state()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Could not send the provider list to the hub: %s", exc)
            await asyncio.sleep(_CATALOG_INTERVAL)

    async def _answer_refresh(self, req_id: int, provider: int | None) -> None:
        """Check the providers again, send the hub what changed, then say so."""
        refresh = self._refresh
        try:
            if refresh is not None and len(self._refresh_replies) <= _MAX_REFRESHES:
                running = self._refreshing.get(provider)
                if running is None:
                    running = asyncio.ensure_future(refresh(provider))
                    self._refreshing[provider] = running
                    running.add_done_callback(
                        lambda _: self._refreshing.pop(provider, None)
                    )
                await asyncio.shield(running)
                await self._send_state()
        except Exception as exc:
            logger.warning("Refresh asked for by the hub failed: %s", exc)
        with contextlib.suppress(ConnectionError, ConnectionClosed):
            await self._send_text({"type": "refreshed", "id": req_id})

    # --- inbound frames ---

    def _on_text(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "request":
            req_id = msg.get("id")
            if not isinstance(req_id, int) or req_id in self._jobs:
                return
            if len(self._jobs) >= self._max_concurrency * _PENDING_FACTOR:
                # Its body frames find no job and are dropped.
                self._refuse(req_id, 503, "worker is overloaded; try again later")
                return
            job = _Job(req_id, msg)
            self._jobs[req_id] = job
            self.jobs_total += 1
            job.task = asyncio.create_task(self._run_job(job))
        elif kind == "cancel":
            cancel_id = msg.get("id")
            target = self._jobs.get(cancel_id) if isinstance(cancel_id, int) else None
            if target is not None and target.task is not None:
                target.task.cancel()
        elif kind == "refresh":
            req_id, provider = msg.get("id"), msg.get("provider")
            if isinstance(req_id, int):
                reply = asyncio.create_task(
                    self._answer_refresh(
                        req_id, provider if isinstance(provider, int) else None
                    )
                )
                self._refresh_replies.add(reply)
                reply.add_done_callback(self._refresh_replies.discard)
        else:
            logger.debug("Worker ignoring hub frame %r", kind)

    def _on_bytes(self, data: bytes) -> None:
        kind, req_id, payload = p.decode_binary(data)
        job = self._jobs.get(req_id)
        if job is None:
            return
        if kind == p.REQ_BODY:
            job.body_size += len(payload)
            if job.body_size > _MAX_REQUEST_BODY or job.over_budget:
                self._drop_body(job)
            elif self._body_bytes + len(payload) > self._body_budget:
                job.over_budget = True
                self._drop_body(job)
            else:
                job.body.append(payload)
                job.buffered += len(payload)
                self._body_bytes += len(payload)
        elif kind == p.REQ_END:
            job.body_done.set()

    def _drop_body(self, job: _Job) -> None:
        """Free a job's buffered body (it is refused, or done with it)."""
        job.body.clear()
        self._body_bytes -= job.buffered
        job.buffered = 0

    def _refuse(self, req_id: int, status: int, message: str) -> None:
        async def reply() -> None:
            with contextlib.suppress(Exception):
                await self._reply_json(req_id, status, {"error": message})

        task = asyncio.create_task(reply())
        self._refusals.add(task)
        task.add_done_callback(self._refusals.discard)

    def _cancel_all_jobs(self) -> None:
        for job in list(self._jobs.values()):
            if job.task is not None:
                job.task.cancel()
            self._drop_body(job)
        self._jobs.clear()
        for task in (*self._refresh_replies, *self._refreshing.values()):
            task.cancel()

    # --- outbound frames ---

    async def _send_text(self, msg: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            raise ConnectionError("not connected")
        async with self._send_lock:
            await ws.send(p.encode_json(msg))

    async def _send_bytes(self, data: bytes) -> None:
        ws = self._ws
        if ws is None:
            raise ConnectionError("not connected")
        async with self._send_lock:
            await ws.send(data)

    async def _reply_json(self, req_id: int, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        await self._send_text(
            {
                "type": "response",
                "id": req_id,
                "status": status,
                "headers": [["content-type", "application/json"]],
            }
        )
        await self._send_bytes(p.encode_binary(p.RESP_BODY, req_id, data))
        await self._send_bytes(p.encode_binary(p.RESP_END, req_id))

    # --- job execution ---

    async def _run_job(self, job: _Job) -> None:
        req_id = job.id
        try:
            async with self._slots:
                await self._execute(job)
        except asyncio.CancelledError:
            pass
        except ConnectionError, ConnectionClosed:
            pass
        except Exception as exc:
            logger.exception("Worker job %d failed", req_id)
            with contextlib.suppress(Exception):
                await self._send_text(
                    {
                        "type": "error",
                        "id": req_id,
                        "kind": "internal",
                        "message": str(exc),
                    }
                )
        finally:
            if self._jobs.get(req_id) is job:
                del self._jobs[req_id]
            self._drop_body(job)

    async def _execute(self, job: _Job) -> None:
        req_id = job.id
        meta = job.meta
        target = str(meta.get("target") or "")
        method = str(meta.get("method") or "GET").upper()
        path = str(meta.get("path") or "/")

        await asyncio.wait_for(job.body_done.wait(), timeout=120)
        if job.body_size > _MAX_REQUEST_BODY:
            await self._reply_json(req_id, 413, {"error": "request body too large"})
            return
        if job.over_budget:
            await self._reply_json(
                req_id, 503, {"error": "worker is busy with large requests; try later"}
            )
            return

        base = self._upstreams.get(target)
        if not base:
            await self._reply_json(
                req_id, 502, {"error": f"worker does not serve {target or 'that'} API"}
            )
            return
        if not path_allowed(method, path, self._allow_admin):
            await self._reply_json(
                req_id,
                403,
                {"error": f"{p.REFUSED_PREFIX} {method} {path.split('?', 1)[0]}"},
            )
            return

        headers = p.filter_headers(meta.get("headers") or [])
        ours = {p.HUB_HEADER.lower(), p.PROVIDER_HEADER.lower(), RELAY_HEADER.lower()}
        headers = [h for h in headers if h[0].lower() not in ours]
        headers.append(["accept-encoding", "identity"])
        # Tells this router (the usual upstream) to use only the providers
        # shared with the hub; any other upstream ignores it.
        headers.append([p.HUB_HEADER, p.HUB_HEADER_VALUE])
        provider = meta.get("provider")
        if self._catalog is not None and isinstance(provider, int):
            # A job for one of the providers shared individually.
            headers.append([p.PROVIDER_HEADER, str(provider)])
        if self._upstream_api_key:
            headers.append(["API-KEY", self._upstream_api_key])
        if target in self._relay_targets:
            headers.append([RELAY_HEADER, relay_token()])

        request = self._http.build_request(
            method,
            base + path,
            headers=[(k, v) for k, v in headers],
            content=b"".join(job.body) or None,
        )
        try:
            response = await self._http.send(request, stream=True)
        except httpx.ConnectError as exc:
            await self._send_text(
                {"type": "error", "id": req_id, "kind": "connect", "message": str(exc)}
            )
            return
        except httpx.TimeoutException as exc:
            await self._send_text(
                {"type": "error", "id": req_id, "kind": "timeout", "message": str(exc)}
            )
            return

        try:
            await self._send_text(
                {
                    "type": "response",
                    "id": req_id,
                    "status": response.status_code,
                    "headers": p.filter_headers(response.headers.multi_items()),
                }
            )
            try:
                async for data in response.aiter_bytes():
                    for piece in p.chunks(data):
                        await self._send_bytes(
                            p.encode_binary(p.RESP_BODY, req_id, piece)
                        )
            except httpx.HTTPError as exc:
                kind = (
                    "timeout" if isinstance(exc, httpx.TimeoutException) else "upstream"
                )
                await self._send_text(
                    {"type": "error", "id": req_id, "kind": kind, "message": str(exc)}
                )
                return
            await self._send_bytes(p.encode_binary(p.RESP_END, req_id))
        finally:
            await response.aclose()


class WorkerLinkManager:
    """Owns the optional worker link and rebuilds it when settings change.

    Environment variables win over values saved from the dashboard so that
    container deployments can pin the hub URL and token.
    """

    DB_HUB_URL = "worker_hub_url"
    DB_TOKEN = "worker_token"  # noqa: S105  # settings key name, not a secret
    DB_EXPOSE = "worker_expose"

    def __init__(self, db: Any, pm: Any = None) -> None:
        self._db = db
        # The provider manager, for which providers the hub may use.
        self._pm = pm
        self._client: WorkerClient | None = None
        self._lock = asyncio.Lock()
        self.source: str = "none"

    @property
    def db(self) -> Any:
        return self._db

    @staticmethod
    def env_configured() -> bool:
        from ..config import settings

        return bool(settings.worker_hub_url.strip() and settings.worker_token.strip())

    async def resolved_config(self) -> tuple[str, str, str]:
        from ..config import settings

        if self.env_configured():
            return settings.worker_hub_url.strip(), settings.worker_token.strip(), "env"
        url = (await self._db.get_app_setting(self.DB_HUB_URL) or "").strip()
        token = await self._saved_token()
        if url and token:
            return url, token, "dashboard"
        return url, token, "none"

    async def _saved_token(self) -> str:
        """The dashboard-saved hub token, decrypted.

        Older releases stored it in plain text; such a value is used as it
        is and saved again encrypted.
        """
        stored = (await self._db.get_app_setting(self.DB_TOKEN) or "").strip()
        if not stored:
            return ""
        try:
            token, resave = decrypt_setting(stored)
        except ApiKeyUnavailableError as exc:
            logger.warning("Saved worker hub token: %s", exc)
            return ""
        if resave:
            await self._db.set_app_setting(self.DB_TOKEN, encrypt_setting(token))
        return token

    @staticmethod
    def expose_env_locked() -> bool:
        from ..config import settings

        return settings.worker_expose.strip().lower() in p.EXPOSE_MODES

    async def resolved_expose(self) -> str:
        """How the hub sees this router's providers: one, or each on its own."""
        from ..config import settings

        if self.expose_env_locked():
            return settings.worker_expose.strip().lower()
        saved = (await self._db.get_app_setting(self.DB_EXPOSE) or "").strip()
        return saved if saved in p.EXPOSE_MODES else p.EXPOSE_COMBINED

    async def save_expose(self, mode: str) -> None:
        if mode not in p.EXPOSE_MODES:
            raise ValueError(f"expose must be one of {', '.join(p.EXPOSE_MODES)}")
        await self._db.set_app_setting(self.DB_EXPOSE, mode)
        await self.reload()

    async def hub_catalog(self) -> list[dict[str, Any]]:
        """The providers the hub may use, as a ``catalog`` frame lists them."""
        providers = await self._db.list_providers()
        if self._pm is not None:
            providers = self._pm.hub_offers(providers)
        else:
            providers = [
                prov
                for prov in providers
                if prov.hub_shared and prov.private_to_user_id is None
            ]
        out: list[dict[str, Any]] = []
        for prov in providers:
            if prov.id is None:
                continue
            entry = {"id": prov.id, "name": prov.name, "locality": prov.locality}
            if prov.status == ProviderStatus.OFFLINE:
                entry["online"] = False
                if self._pm is not None:
                    entry["reason"] = self._pm.offline_reason(prov)
            digest = await self._listing_digest(prov.id)
            if digest is not None:
                entry["models"] = digest
            out.append(entry)
        return out

    async def _listing_digest(self, provider_id: int | None = None) -> str | None:
        """What the hub is listed, as a digest; None before routing starts."""
        router = self._pm.router if self._pm is not None else None
        if router is None:
            return None
        return await hub_listing_digest(self._db, router, provider_id)

    async def _refresh_shared(self, provider_id: int | None) -> None:
        """The hub asked: check the providers it may use again, one or all."""
        shared = self._pm.hub_offers(await self._db.list_providers())
        await self._pm.recheck(
            [prov for prov in shared if provider_id in (None, prov.id)]
        )
        if self._pm.router is not None:
            # The hub reads the model lists next; they come from this table.
            await self._pm.router.rebuild()

    async def reload(self) -> None:
        from ..config import settings

        async with self._lock:
            if self._client is not None:
                await self._client.stop()
                self._client = None
                router_identity.set_hub_id(None)
            url, token, source = await self.resolved_config()
            self.source = source
            if source == "none":
                return
            relay_targets = frozenset(
                target
                for target, url in (
                    ("ollama", settings.worker_ollama_url),
                    ("llamacpp", settings.worker_llamacpp_url),
                )
                if not url.strip()
            )
            ollama = settings.worker_ollama_url.strip() or (
                f"http://127.0.0.1:{settings.api_port}"
            )
            lcpp = settings.worker_llamacpp_url.strip() or (
                f"http://127.0.0.1:{settings.llamacpp_port}"
            )
            if ollama.lower() == "none":
                ollama = ""
            if lcpp.lower() == "none":
                lcpp = ""
            individual = await self.resolved_expose() == p.EXPOSE_INDIVIDUAL
            # Another upstream's models are not this router's to report on.
            own = bool(relay_targets) and self._pm is not None
            self._client = WorkerClient(
                hub_url=normalize_hub_url(url),
                token=token,
                ollama_url=ollama,
                llamacpp_url=lcpp,
                max_concurrency=settings.worker_max_concurrency,
                allow_admin=settings.worker_allow_admin,
                upstream_api_key=settings.worker_upstream_api_key,
                max_body_bytes_in_flight=settings.worker_max_body_bytes_in_flight,
                relay_targets=relay_targets,
                catalog=self.hub_catalog if individual else None,
                digest=self._listing_digest if own and not individual else None,
                refresh=self._refresh_shared if own else None,
            )
            self._client.start()

    async def save(self, hub_url: str, token: str | None) -> None:
        await self._db.set_app_setting(self.DB_HUB_URL, hub_url.strip())
        if token is not None:
            token = token.strip()
            await self._db.set_app_setting(
                self.DB_TOKEN, encrypt_setting(token) if token else ""
            )
        await self.reload()

    async def status(self) -> dict[str, Any]:
        url, token, source = await self.resolved_config()
        out: dict[str, Any] = {
            "configured": source != "none",
            "source": source,
            "env_locked": source == "env",
            "hub_url": url,
            "token_set": bool(token),
            "state": "disabled",
            "router_id": router_identity.router_id(),
            "expose": await self.resolved_expose(),
            "expose_env_locked": self.expose_env_locked(),
        }
        if self._client is not None:
            live = self._client.status()
            live["socket_url"] = live.pop("hub_url")
            out.update(live)
        return out

    async def stop(self) -> None:
        async with self._lock:
            if self._client is not None:
                await self._client.stop()
                self._client = None
                router_identity.set_hub_id(None)


def normalize_hub_url(raw: str) -> str:
    """Accept ``https://hub``, ``wss://hub`` or a full socket URL."""
    url = raw.strip().rstrip("/")
    if url.startswith("https://"):
        url = "wss://" + url[len("https://") :]
    elif url.startswith("http://"):
        url = "ws://" + url[len("http://") :]
    elif not url.startswith(("ws://", "wss://")):
        url = "wss://" + url
    scheme, _, rest = url.partition("://")
    if "/" not in rest:
        url = f"{scheme}://{rest}{p.WS_PATH}"
    return url
