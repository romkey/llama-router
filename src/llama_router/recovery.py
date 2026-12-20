"""Noticing, in the background, that what was down works again.

:class:`RecoveryProber` ticks every couple of seconds. Each tick looks for
requests left waiting in silence (``OutageTracker.find_stalls``) and checks
the outages that are due: a provider that could not be reached gets an
ordinary health check, which also moves it to another live address; a model
that failed on a local provider is asked for a single token (or one
embedding). Cloud providers are never sent inference, since it costs money;
a live request tries those instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx

from .config import settings
from .endpoints import EMBED
from .models import Provider, ProviderStatus
from .outages import Outage, classify

if TYPE_CHECKING:
    from .provider_manager import ProviderManager

logger = logging.getLogger(__name__)

TICK_S = 2.0
# Long enough to load a model; a hung server holds a check no longer.
_CHECK_TIMEOUT = httpx.Timeout(10.0, read=120.0)


class RecoveryProber:
    def __init__(self, pm: ProviderManager) -> None:
        self._pm = pm
        self._task: asyncio.Task[None] | None = None
        # One check at a time per provider.
        self._checks: dict[int, asyncio.Task[None]] = {}

    def start(self) -> None:
        if self._task is not None:
            return
        outages = self._pm.stats.outages
        outages.prober_running = True
        outages.check_models = settings.recovery_probe_enabled
        self._task = asyncio.create_task(self._run(), name="recovery-prober")

    async def stop(self) -> None:
        self._pm.stats.outages.prober_running = False
        task, self._task = self._task, None
        tasks = [t for t in (task, *self._checks.values()) if t is not None]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._checks.clear()

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(TICK_S)
            try:
                self.tick()
            except Exception:
                logger.exception("Recovery check failed to start")

    def tick(self) -> None:
        outages = self._pm.stats.outages
        outages.find_stalls(settings.stall_seconds)
        for outage in outages.due():
            pid = outage.provider_id
            if pid in self._checks:
                continue
            task = asyncio.create_task(self._check(outage), name=f"recovery-{pid}")
            self._checks[pid] = task
            task.add_done_callback(partial(self._done, pid))

    def _done(self, pid: int, _task: asyncio.Task[None]) -> None:
        self._checks.pop(pid, None)

    async def wait(self) -> None:
        """Wait for the checks running now (tests)."""
        await asyncio.gather(*list(self._checks.values()))

    async def _check(self, outage: Outage) -> None:
        outages = self._pm.stats.outages
        why: str | None
        try:
            why = await self._still_failing(outage)
        except Exception as exc:
            logger.exception("Recovery check of provider %d", outage.provider_id)
            why = type(exc).__name__
        if not outages.is_current(outage):
            return  # a live request settled it meanwhile
        if why is None:
            outages.recovered(outage)
        else:
            outages.still_down(outage, why)

    async def _still_failing(self, outage: Outage) -> str | None:
        """Why the target is still down, or None when it works."""
        provider = await self._pm._db.get_provider(outage.provider_id)
        if provider is None:
            self._pm.stats.outages.forget(outage.provider_id)
            return "removed"
        if outage.target is None:
            status = await self._pm.check_provider(provider)
            return "unreachable" if status == ProviderStatus.OFFLINE else None
        if provider.status == ProviderStatus.OFFLINE:
            return "provider is offline"  # the health loop watches for it
        return await self._ask_model(provider, *outage.target)

    async def _ask_model(self, provider: Provider, model: str, cls: str) -> str | None:
        pid = provider.require_id()
        clients = self._pm.clients
        client = clients.ollama.get(pid) or clients.llamacpp.get(pid)
        if client is None:
            return "no reachable address"
        name = await self._pm._db.get_backend_model_name(pid, model)
        path, body = _question(provider.is_ollama, name, cls)
        # Not counted as a request, but keeps the client open.
        pinned = clients.pin(pid)
        try:
            resp = await client._post(
                path, op="Recovery check", json=body, timeout=_CHECK_TIMEOUT
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            failure = classify(exc)
            # Any other answer (such as 400) still comes from a live model.
            return failure.reason if failure is not None else None
        finally:
            with contextlib.suppress(Exception):
                await clients.unpin(pinned)
        return None


def _question(ollama: bool, model: str, cls: str) -> tuple[str, dict[str, Any]]:
    """The cheapest request that makes *model* do its work."""
    if cls == EMBED:
        path = "/api/embed" if ollama else "/v1/embeddings"
        return path, {"model": model, "input": "hi"}
    if ollama:
        return "/api/generate", {
            "model": model,
            "prompt": "hi",
            "stream": False,
            "options": {"num_predict": 1},
        }
    return "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }
