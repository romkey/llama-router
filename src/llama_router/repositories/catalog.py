"""Changes to the providers and models on offer (``catalog_changes``)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from ..catalog_changes import CatalogChange, Snapshot
from ..db_sql import qmark
from .base import Repository, _utc_datetime


class CatalogRepository(Repository):
    async def current_catalog(self) -> Snapshot:
        """Every provider everyone may use, and its models, now, in one
        consistent query. A user's private worker is nobody else's news; it is
        added to the catalog when it is shared."""
        rows = await self._select_all(
            "SELECT p.id, p.name, p.created_at, pm.name AS model "
            "FROM providers p LEFT JOIN provider_models pm ON pm.provider_id = p.id "
            "WHERE p.private_to_user_id IS NULL "
            "ORDER BY p.id, pm.name"
        )
        out: Snapshot = {}
        for r in rows:
            # SQLite gives a deleted provider's id to the next one added, so
            # the id alone does not say it is the same provider.
            created = _utc_datetime(r["created_at"])
            key = f"{r['id']}@{created.isoformat() if created else ''}"
            entry = out.setdefault(key, {"name": str(r["name"]), "models": []})
            if r["model"] is not None and r["model"] not in entry["models"]:
                entry["models"].append(str(r["model"]))
        return out

    async def get_catalog_snapshot(self) -> Snapshot | None:
        """The catalog as last recorded; None before the first time."""
        row = await self._select_one("SELECT data FROM catalog_snapshot WHERE id = 1")
        if row is None:
            return None
        data: Snapshot = json.loads(row["data"])
        return data

    async def record_catalog(
        self,
        snapshot: Snapshot,
        changes: list[CatalogChange],
        at: datetime,
        *,
        first: bool,
    ) -> None:
        """Store *changes* and the *snapshot* they lead to, both or neither."""
        sql = (
            "INSERT INTO catalog_snapshot (data, id) VALUES (?, 1)"
            if first
            else "UPDATE catalog_snapshot SET data = ? WHERE id = 1"
        )
        sf = self._require_session_factory()
        async with sf() as session, session.begin():
            stmt, bind = qmark(sql, json.dumps(snapshot))
            await session.execute(stmt, bind)
            for c in changes:
                stmt, bind = qmark(
                    "INSERT INTO catalog_changes "
                    "(at, kind, provider_name, previous_name, model_name) "
                    "VALUES (?, ?, ?, ?, ?)",
                    self._bind_time(at),
                    c.kind,
                    c.provider,
                    c.previous_name,
                    c.model,
                )
                await session.execute(stmt, bind)

    async def list_catalog_changes(
        self, start: datetime, end: datetime
    ) -> list[CatalogChange]:
        """Changes from *start* up to, not including, *end*, oldest first."""
        rows = await self._select_all(
            "SELECT kind, provider_name, previous_name, model_name "
            "FROM catalog_changes WHERE at >= ? AND at < ? ORDER BY id",
            (self._bind_time(start), self._bind_time(end)),
        )
        return [
            CatalogChange(
                kind=r["kind"],
                provider=r["provider_name"],
                model=r["model_name"],
                previous_name=r["previous_name"],
            )
            for r in rows
        ]

    async def last_catalog_change_before(self, when: datetime) -> datetime | None:
        row = await self._select_one(
            "SELECT MAX(at) AS at FROM catalog_changes WHERE at < ?",
            (self._bind_time(when),),
        )
        return _utc_datetime(row["at"]) if row else None

    async def first_catalog_change_from(self, when: datetime) -> datetime | None:
        row = await self._select_one(
            "SELECT MIN(at) AS at FROM catalog_changes WHERE at >= ?",
            (self._bind_time(when),),
        )
        return _utc_datetime(row["at"]) if row else None

    async def delete_catalog_changes_before(self, before: datetime) -> int:
        return await self._execute_rowcount(
            "DELETE FROM catalog_changes WHERE at < ?", (self._bind_time(before),)
        )

    # --- who is emailed ---

    async def set_digest_preferences(
        self, user_id: int, frequency: str, email: str | None, *, start: datetime
    ) -> None:
        """Set how often the user is emailed and where (None: the account's
        address). Someone who had it off is told of changes from *start*."""
        # digest_sent_through is assigned first: MySQL evaluates SET left to
        # right and would otherwise compare against the new frequency.
        await self._execute(
            "UPDATE dashboard_users SET digest_sent_through = "
            "CASE WHEN digest_frequency = 'none' OR digest_sent_through IS NULL "
            "THEN ? ELSE digest_sent_through END, "
            "digest_frequency = ?, digest_email = ? WHERE id = ?",
            (self._bind_time(start), frequency, email, user_id),
        )

    async def list_digest_subscribers(self) -> list[dict[str, Any]]:
        """Approved users who asked for a digest and have an address."""
        rows = await self._select_all(
            "SELECT id, digest_frequency, digest_sent_through, "
            "COALESCE(digest_email, email) AS address FROM dashboard_users "
            "WHERE digest_frequency <> 'none' AND approved = 1 "
            "AND digest_sent_through IS NOT NULL ORDER BY id"
        )
        return [
            {
                "id": int(r["id"]),
                "frequency": r["digest_frequency"],
                "sent_through": _utc_datetime(r["digest_sent_through"]),
                "address": r["address"],
            }
            for r in rows
            if r["address"]
        ]

    async def move_digest_sent_through(
        self, user_id: int, old: datetime, new: datetime
    ) -> bool:
        """Move the user's mark from *old* to *new*; False when it is no
        longer at *old* (someone else is sending this digest)."""
        return bool(
            await self._execute_rowcount(
                "UPDATE dashboard_users SET digest_sent_through = ? "
                "WHERE id = ? AND digest_sent_through = ?",
                (self._bind_time(new), user_id, self._bind_time(old)),
            )
        )
