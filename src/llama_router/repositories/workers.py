"""Workers (hub side)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..db_events import CHANGE_PROVIDERS
from ..db_sql import cursor_rowcount, qmark
from ..models import SHARING_APPROVED, SHARING_PRIVATE, SHARING_REQUESTED
from .base import Repository

# workers.notice_pending: what admins are still to be emailed about (0: nothing).
NOTICE_REGISTERED = 1
NOTICE_OFFER = 2


class WorkerRepository(Repository):
    async def create_worker(
        self,
        name: str,
        token_hash: str,
        token_prefix: str,
        provider_id: int,
        token_expires_at: int | None = None,
        *,
        owner_user_id: int | None = None,
        sharing: str = SHARING_PRIVATE,
        notify_admins: bool = False,
    ) -> int:
        """*owner_user_id* is the user who registered it for themselves
        (None: an admin added it for everyone, and *sharing* means nothing)."""
        return await self._insert_get_id(
            "INSERT INTO workers "
            "(name, token_hash, token_prefix, provider_id, token_expires_at, "
            "owner_user_id, sharing, notice_pending) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                name,
                token_hash,
                token_prefix,
                provider_id,
                token_expires_at,
                owner_user_id,
                sharing,
                NOTICE_REGISTERED if notify_admins else 0,
            ),
        )

    async def list_workers(
        self, owner_user_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Every worker, or only those *owner_user_id* registered."""
        where = ""
        params: tuple[Any, ...] = ()
        if owner_user_id is not None:
            where, params = " WHERE w.owner_user_id = ?", (owner_user_id,)
        rows = await self._select_all(
            "SELECT w.*, u.username AS owner FROM workers w "  # noqa: S608 - fixed SQL fragments; values are bound
            f"LEFT JOIN dashboard_users u ON u.id = w.owner_user_id{where} "
            "ORDER BY w.name",
            params,
        )
        return [_row_to_worker(r) for r in rows]

    async def set_worker_sharing(
        self,
        worker_id: int,
        sharing: str,
        *,
        expected: tuple[str, ...],
    ) -> bool:
        """Move a user's worker to *sharing* if it is in one of the *expected*
        states now, and show or hide its providers to match, both or neither.
        False when it was in another state (or is gone).

        Admins are to be emailed about an offer; taking it back drops that
        but not a registration they have yet to hear of, and their own
        decision is no news."""
        marks = ", ".join("?" for _ in expected)
        sf = self._require_session_factory()
        async with sf() as session, session.begin():
            stmt, bind = qmark(
                "UPDATE workers SET sharing = ?, "  # noqa: S608 - placeholders only; values are bound
                "notice_pending = CASE WHEN ? = 1 AND notice_pending = 1 "
                "THEN 1 ELSE ? END "
                f"WHERE id = ? AND owner_user_id IS NOT NULL AND sharing IN ({marks})",
                sharing,
                int(sharing in (SHARING_REQUESTED, SHARING_PRIVATE)),
                NOTICE_OFFER if sharing == SHARING_REQUESTED else 0,
                worker_id,
                *expected,
            )
            if not cursor_rowcount(await session.execute(stmt, bind)):
                return False
            for column in ("id", "worker_parent_id"):
                stmt, bind = qmark(
                    "UPDATE providers SET private_to_user_id = "  # noqa: S608 - fixed column names; values are bound
                    "(SELECT CASE WHEN w.sharing = ? THEN NULL "
                    "ELSE w.owner_user_id END FROM workers w WHERE w.id = ?) "
                    f"WHERE {column} = (SELECT provider_id FROM workers WHERE id = ?)",
                    SHARING_APPROVED,
                    worker_id,
                    worker_id,
                )
                await session.execute(stmt, bind)
        self._changed(CHANGE_PROVIDERS)
        return True

    async def list_worker_notices(self) -> list[dict[str, Any]]:
        """Workers that admins are still to be emailed about, by name."""
        return [w for w in await self.list_workers() if w["notice_pending"]]

    async def clear_worker_notice(self, worker_id: int, sharing: str) -> None:
        """Admins were told about the worker while it was *sharing*; news
        since then stays pending."""
        await self._execute(
            "UPDATE workers SET notice_pending = 0 WHERE id = ? AND sharing = ?",
            (worker_id, sharing),
        )

    async def list_admin_addresses(self) -> list[str]:
        """Where to email the admins who have given an address."""
        rows = await self._select_all(
            "SELECT DISTINCT COALESCE(digest_email, email) AS address "
            "FROM dashboard_users WHERE is_admin = 1 AND approved = 1"
        )
        return sorted(str(r["address"]) for r in rows if r["address"])

    async def get_worker(self, worker_id: int) -> dict[str, Any] | None:
        row = await self._select_one("SELECT * FROM workers WHERE id = ?", (worker_id,))
        return _row_to_worker(row) if row else None

    async def get_worker_by_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        row = await self._select_one(
            "SELECT * FROM workers WHERE token_hash = ?", (token_hash,)
        )
        return _row_to_worker(row) if row else None

    async def get_worker_by_provider(self, provider_id: int) -> dict[str, Any] | None:
        row = await self._select_one(
            "SELECT * FROM workers WHERE provider_id = ?", (provider_id,)
        )
        return _row_to_worker(row) if row else None

    async def set_worker_token(
        self,
        worker_id: int,
        token_hash: str,
        token_prefix: str,
        token_expires_at: int | None = None,
    ) -> None:
        await self._execute(
            "UPDATE workers SET token_hash = ?, token_prefix = ?, "
            "token_expires_at = ? WHERE id = ?",
            (token_hash, token_prefix, token_expires_at, worker_id),
        )

    async def set_worker_enabled(self, worker_id: int, enabled: bool) -> None:
        await self._execute(
            "UPDATE workers SET enabled = ? WHERE id = ?", (int(enabled), worker_id)
        )

    async def touch_worker_connected(
        self, worker_id: int, remote_addr: str | None
    ) -> None:
        await self._execute(
            "UPDATE workers SET last_connected_at = CURRENT_TIMESTAMP, "
            "last_remote_addr = ? WHERE id = ?",
            (remote_addr, worker_id),
        )

    async def delete_worker(self, worker_id: int) -> None:
        await self._execute("DELETE FROM workers WHERE id = ?", (worker_id,))


def _row_to_worker(row: Mapping[str, Any]) -> dict[str, Any]:
    pid = row.get("provider_id")
    expires = row.get("token_expires_at")
    owner = row.get("owner_user_id")
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "token_prefix": row["token_prefix"],
        "token_expires_at": None if expires is None else int(expires),
        "provider_id": int(pid) if pid is not None else None,
        "enabled": bool(row["enabled"]),
        "created_at": row["created_at"],
        "last_connected_at": row["last_connected_at"],
        "last_remote_addr": row["last_remote_addr"],
        "owner_user_id": None if owner is None else int(owner),
        "owner": row.get("owner"),
        "sharing": row["sharing"],
        "notice_pending": bool(row["notice_pending"]),
    }
