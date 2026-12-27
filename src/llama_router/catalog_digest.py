"""Records catalog changes and emails them to the users who asked.

Each user picks ``none``, ``daily`` or ``weekly`` on the Account page. Digests
go out from ``LLAMA_ROUTER_DIGEST_HOUR`` (server time): daily ones cover up to
the end of the day before, weekly ones go on Mondays and cover up to Sunday.
A digest starts where the user's last one ended (``digest_sent_through``), so
one missed while the router or the mail server was down is made up by the
next. With nothing changed no email is sent.

The same task sends administrators the emails about users' workers
(``worker_notices``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import smtplib
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from . import mailer
from .catalog_changes import (
    ProviderSummary,
    diff,
    headline,
    local_day,
    midnight,
    period_start,
    range_label,
    summarize,
)
from .config import settings
from .database import Database

logger = logging.getLogger(__name__)

INTERVAL_S = 300.0
# After a failed email, leave that user alone for this long.
RETRY_S = 3600.0
# Most models an email lists for one provider in each direction.
MAX_LISTED = 25


async def record_changes(db: Database, *, now: datetime | None = None) -> int:
    """Record how the catalog differs from last time; how many changes. The
    first call only takes the snapshot later ones compare against."""
    before = await db.get_catalog_snapshot()
    current = await db.current_catalog()
    if before == current:
        return 0
    changes = [] if before is None else diff(before, current)
    await db.record_catalog(
        current, changes, now or datetime.now(UTC), first=before is None
    )
    return len(changes)


def due_through(frequency: str, now: datetime) -> datetime:
    """The end of the latest period whose digest should be out by *now*."""
    local = now.astimezone().replace(tzinfo=None)
    day = (local - timedelta(hours=settings.digest_hour)).date()
    return midnight(period_start(frequency, day))


def dashboard_url() -> str:
    """The dashboard's external address, or "" when no setting gives it."""
    url = (
        settings.dashboard_url
        or settings.oidc_redirect_base_url
        or settings.dashboard_webauthn_origin
    )
    return url.strip().rstrip("/")


def _models(sign: str, names: list[str]) -> list[str]:
    lines = [f"  {sign} {' '.join(n.split())}" for n in names[:MAX_LISTED]]
    if len(names) > MAX_LISTED:
        lines.append(f"  {sign} and {len(names) - MAX_LISTED} more")
    return lines


def email_body(summary: list[ProviderSummary], label: str) -> str:
    lines = [f"Providers and models on llama-router, {label}:", headline(summary), ""]
    for p in summary:
        name = " ".join(p.name.split())
        note = f" ({p.status})" if p.status else ""
        if p.previous_name:
            note += f" (was {' '.join(p.previous_name.split())})"
        lines.append(name + note)
        lines += _models("+", p.models_added)
        lines += _models("-", p.models_removed)
        lines.append("")
    base = dashboard_url()
    if base:
        lines.append(f"All changes: {base}/changes")
        lines.append(f"Change how often you get this: {base}/account/security#digest")
    else:
        lines.append(
            "See all changes on the dashboard's Changes page, and choose how "
            "often you get this email on your Account page."
        )
    return "\n".join(lines) + "\n"


class CatalogDigest:
    """The background task: records changes, then sends the digests due."""

    def __init__(self, db: Database) -> None:
        # Imported here: worker_notices uses this module's helpers.
        from .worker_notices import WorkerNotices

        self._db = db
        self._notices = WorkerNotices(db)
        self._task: asyncio.Task[None] | None = None
        self._retry_at: dict[int, float] = {}
        self.clock: Callable[[], float] = time.monotonic
        self.send: Callable[[str, str, str], Awaitable[None]] = mailer.send

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="catalog-digest")

    async def _run(self) -> None:
        while True:
            try:
                await record_changes(self._db)
                await self.send_due()
            except Exception:
                logger.exception("Catalog change check failed")
            try:
                await self._notices.send_pending()
            except Exception:
                logger.exception("Email about new workers failed")
            await asyncio.sleep(INTERVAL_S)

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def send_due(self, *, now: datetime | None = None) -> int:
        """Email everyone whose digest is due; how many were sent."""
        if not mailer.configured():
            return 0
        now = now or datetime.now(UTC)
        sent = 0
        for user in await self._db.list_digest_subscribers():
            if self.clock() >= self._retry_at.get(user["id"], 0.0):
                sent += await self._send_to(user, now)
        return sent

    async def _send_to(self, user: dict[str, Any], now: datetime) -> bool:
        user_id, start = user["id"], user["sent_through"]
        end = due_through(user["frequency"], now)
        if end <= start:
            return False
        summary = summarize(await self._db.list_catalog_changes(start, end))
        # Moved before sending, so no digest goes out twice; moved back when
        # sending fails.
        if not await self._db.move_digest_sent_through(user_id, start, end):
            return False
        if not summary:
            return False
        label = range_label(local_day(start), local_day(end))
        try:
            await self.send(
                user["address"],
                f"llama-router: {headline(summary)}",
                email_body(summary, label),
            )
        except (OSError, ValueError) as exc:
            await self._db.move_digest_sent_through(user_id, end, start)
            self._retry_at[user_id] = self.clock() + RETRY_S
            code = (
                exc.smtp_code if isinstance(exc, smtplib.SMTPResponseException) else ""
            )
            logger.warning(
                "Digest for dashboard user %d not sent, trying again later: %s %s",
                user_id,
                type(exc).__name__,
                code,
            )
            return False
        self._retry_at.pop(user_id, None)
        return True
