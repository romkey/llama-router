"""Emails administrators about workers users register or offer to share.

A worker's ``notice_pending`` is set when its owner registers it or offers it
to everyone, and cleared once an email naming it was sent, so a notice is not
lost while the mail server is down. One email covers everything pending.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from . import mailer
from .catalog_digest import RETRY_S, dashboard_url
from .database import Database
from .models import SHARING_REQUESTED

logger = logging.getLogger(__name__)


def _wants_approval(worker: dict[str, Any]) -> bool:
    return bool(worker["sharing"] == SHARING_REQUESTED)


def subject(workers: list[dict[str, Any]]) -> str:
    asking = sum(map(_wants_approval, workers))
    if asking:
        noun = "worker is" if asking == 1 else "workers are"
        return f"llama-router: {asking} {noun} waiting for approval"
    noun = "new worker" if len(workers) == 1 else "new workers"
    return f"llama-router: {len(workers)} {noun}"


def body(workers: list[dict[str, Any]]) -> str:
    lines = []
    asking = [w for w in workers if _wants_approval(w)]
    private = [w for w in workers if not _wants_approval(w)]
    if asking:
        lines.append("Offered to every user, waiting for an administrator's approval:")
        lines += [f"  {w['name']} (from {w['owner']})" for w in asking]
        lines.append("")
    if private:
        lines.append("Registered for the owner's own use:")
        lines += [f"  {w['name']} (from {w['owner']})" for w in private]
        lines.append("")
    lines.append("Nobody but its owner can use a worker until it is approved.")
    base = dashboard_url()
    lines.append(
        f"Workers: {base}/?tab=workers"
        if base
        else "See the Workers tab of the dashboard."
    )
    return "\n".join(lines) + "\n"


class WorkerNotices:
    """Sends what is pending; ``CatalogDigest``'s task calls it."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._retry_at = 0.0
        self._warned = False
        self.clock: Callable[[], float] = time.monotonic
        self.send: Callable[[str, str, str], Awaitable[None]] = mailer.send

    async def send_pending(self) -> int:
        """Email the administrators; how many of them were reached."""
        if not mailer.configured() or self.clock() < self._retry_at:
            return 0
        workers = await self._db.list_worker_notices()
        if not workers:
            return 0
        addresses = await self._db.list_admin_addresses()
        if not addresses:
            if not self._warned:
                logger.warning(
                    "No administrator has an email address, so none is told about "
                    "new workers; set one on the Account page"
                )
            self._warned = True
            return 0
        self._warned = False
        title, text = subject(workers), body(workers)
        sent = 0
        for address in addresses:
            try:
                await self.send(address, title, text)
                sent += 1
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Email about new workers not sent to an administrator: %s",
                    type(exc).__name__,
                )
        if not sent:
            self._retry_at = self.clock() + RETRY_S
            return 0
        for w in workers:
            await self._db.clear_worker_notice(int(w["id"]), str(w["sharing"]))
        return sent
