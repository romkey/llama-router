"""API keys, auth settings and app settings."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ..db_events import CHANGE_API_KEYS, CHANGE_AUTH_SETTINGS, _notifies
from ..db_sql import qmark
from .base import Repository, _tristate, _utc_datetime

logger = logging.getLogger(__name__)

# Settings ``update_api_key`` may change: everything chosen at creation
# except the secret and the owner.
EDITABLE_FIELDS = frozenset(
    {
        "label",
        "routing_mode",
        "allow_fallback",
        "session_affinity",
        "locality",
        "daily_spend_cap_usd",
        "strict_pins",
        "daily_token_limit",
        "requests_per_minute",
    }
)


class ApiKeyRepository(Repository):
    @_notifies(CHANGE_API_KEYS)
    async def create_api_key(
        self,
        key_prefix: str,
        key_hash: str,
        routing_mode: str,
        allow_fallback: bool,
        session_affinity: bool | None = None,
        locality: str | None = None,
        daily_spend_cap_usd: float | None = None,
        owner_user_id: int | None = None,
        label: str | None = None,
        strict_pins: bool = False,
    ) -> int:
        """*owner_user_id* is the dashboard user who issued the key to
        themselves; None for a key an admin issued. *label* is a free-text
        name shown beside the prefix. *strict_pins* refuses a request whose
        pinned provider can't serve it instead of routing it elsewhere."""
        return await self._insert_get_id(
            "INSERT INTO api_keys "
            "(key_prefix, key_hash, routing_mode, allow_fallback, session_affinity, "
            "locality, daily_spend_cap_usd, owner_user_id, label, strict_pins) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key_prefix,
                key_hash,
                routing_mode,
                int(allow_fallback),
                None if session_affinity is None else int(session_affinity),
                locality,
                daily_spend_cap_usd,
                owner_user_id,
                label,
                int(strict_pins),
            ),
        )

    @_notifies(CHANGE_API_KEYS)
    async def update_api_key(
        self,
        key_id: int,
        fields: dict[str, Any],
        *,
        owner_user_id: int | None = None,
    ) -> bool:
        """Change the settings in *fields* (keys from ``EDITABLE_FIELDS``);
        the others stay. With *owner_user_id*, only a key that user issued to
        themselves matches. Returns whether the key was found."""
        unknown = set(fields) - EDITABLE_FIELDS
        if unknown:
            raise ValueError(f"not editable: {', '.join(sorted(unknown))}")
        values = dict(fields)
        if "allow_fallback" in values:
            values["allow_fallback"] = int(bool(values["allow_fallback"]))
        if "strict_pins" in values:
            values["strict_pins"] = int(bool(values["strict_pins"]))
        if values.get("session_affinity") is not None:
            values["session_affinity"] = int(bool(values["session_affinity"]))
        names = sorted(values)
        where = " WHERE id = ?"
        params: list[Any] = [values[n] for n in names] + [key_id]
        if owner_user_id is not None:
            where += " AND owner_user_id = ?"
            params.append(owner_user_id)
        if not names:
            # Nothing to change: report whether the key exists.
            return await self._key_exists(key_id, owner_user_id)
        # Column names come from EDITABLE_FIELDS, never from the caller.
        assignments = ", ".join(f"{n} = ?" for n in names)
        sql = "UPDATE api_keys SET " + assignments + where  # noqa: S608
        if await self._execute_rowcount(sql, tuple(params)):
            return True
        # MySQL counts only rows whose values changed; look before saying 404.
        return await self._key_exists(key_id, owner_user_id)

    async def _key_exists(self, key_id: int, owner_user_id: int | None) -> bool:
        return await self.get_api_key(key_id, owner_user_id=owner_user_id) is not None

    @_notifies(CHANGE_API_KEYS)
    async def regenerate_api_key(
        self,
        key_id: int,
        key_prefix: str,
        key_hash: str,
        *,
        owner_user_id: int | None = None,
    ) -> bool:
        """Give the key a new secret; its id and settings stay. The old
        secret stops working at once."""
        sql = "UPDATE api_keys SET key_prefix = ?, key_hash = ? WHERE id = ?"
        params: tuple[Any, ...] = (key_prefix, key_hash, key_id)
        if owner_user_id is not None:
            sql += " AND owner_user_id = ?"
            params += (owner_user_id,)
        return bool(await self._execute_rowcount(sql, params))

    async def set_api_key_spend_cap(self, key_id: int, cap_usd: float | None) -> bool:
        """USD a key may spend per UTC day before it is limited to local."""
        return await self.update_api_key(key_id, {"daily_spend_cap_usd": cap_usd})

    async def set_api_key_locality(self, key_id: int, locality: str | None) -> bool:
        """Limit a key to local or cloud providers (None: either)."""
        return await self.update_api_key(key_id, {"locality": locality})

    async def get_api_key(
        self, key_id: int, *, owner_user_id: int | None = None
    ) -> dict[str, Any] | None:
        """One key in the shape ``list_api_keys`` returns, or None."""
        keys = await self._list_api_keys(key_id=key_id, owner_user_id=owner_user_id)
        return keys[0] if keys else None

    async def list_api_keys(
        self, owner_user_id: int | None = None
    ) -> list[dict[str, Any]]:
        """All keys, or only those *owner_user_id* issued to themselves."""
        return await self._list_api_keys(owner_user_id=owner_user_id)

    async def _list_api_keys(
        self, *, key_id: int | None = None, owner_user_id: int | None = None
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if key_id is not None:
            conditions.append("k.id = ?")
            params.append(key_id)
        if owner_user_id is not None:
            conditions.append("k.owner_user_id = ?")
            params.append(owner_user_id)
        where = ("WHERE " + " AND ".join(conditions) + " ") if conditions else ""
        rows = await self._select_all(
            "SELECT "
            "k.id, k.key_prefix, k.routing_mode, k.allow_fallback, k.session_affinity, "
            "k.locality, k.daily_spend_cap_usd, k.created_at, k.last_used_at, "
            "k.owner_user_id, k.label, k.restrict_models, k.strict_pins, "
            "k.restrict_providers, k.daily_token_limit, k.requests_per_minute, "
            "k.expires_at, k.renewal_requested_at, k.renewal_denied_reason, "
            "k.paused_at, k.paused_by_user_id, k.pause_locked, k.pause_reason, "
            "u.username AS owner_username, "
            "COUNT(DISTINCT p.id) AS pin_count, "
            "COUNT(DISTINCT a.model_name) AS allowed_model_count, "
            "COUNT(DISTINCT a.group_id) AS allowed_group_count, "
            "COUNT(DISTINCT ap.provider_id) AS allowed_provider_count "
            "FROM api_keys k "
            "LEFT JOIN api_key_model_pins p ON p.api_key_id = k.id "
            "LEFT JOIN api_key_allowed_models a ON a.api_key_id = k.id "
            "LEFT JOIN api_key_allowed_providers ap ON ap.api_key_id = k.id "
            "LEFT JOIN dashboard_users u ON u.id = k.owner_user_id "
            + where
            + "GROUP BY k.id, k.key_prefix, k.routing_mode, k.allow_fallback, "
            "k.session_affinity, k.locality, k.daily_spend_cap_usd, k.created_at, "
            "k.last_used_at, k.owner_user_id, k.label, k.restrict_models, "
            "k.strict_pins, k.restrict_providers, k.daily_token_limit, "
            "k.requests_per_minute, k.expires_at, k.renewal_requested_at, "
            "k.renewal_denied_reason, "
            "k.paused_at, k.paused_by_user_id, k.pause_locked, k.pause_reason, "
            "u.username "
            "ORDER BY k.created_at DESC, k.id DESC",
            tuple(params),
        )
        return [
            {
                "id": int(r["id"]),
                "key_prefix": r["key_prefix"],
                "routing_mode": r["routing_mode"],
                "allow_fallback": bool(r["allow_fallback"]),
                "session_affinity": _tristate(r["session_affinity"]),
                "locality": r["locality"],
                "daily_spend_cap_usd": r["daily_spend_cap_usd"],
                "created_at": r["created_at"],
                "last_used_at": r["last_used_at"],
                "owner_user_id": (
                    None if r["owner_user_id"] is None else int(r["owner_user_id"])
                ),
                "owner_username": r["owner_username"],
                "label": r["label"],
                "pin_count": int(r["pin_count"] or 0),
                "restrict_models": bool(r["restrict_models"]),
                "strict_pins": bool(r["strict_pins"]),
                "daily_token_limit": _int_or_none(r["daily_token_limit"]),
                "requests_per_minute": _int_or_none(r["requests_per_minute"]),
                **_lifecycle(r),
                "allowed_model_count": int(r["allowed_model_count"] or 0),
                "allowed_group_count": int(r["allowed_group_count"] or 0),
                "restrict_providers": bool(r["restrict_providers"]),
                "allowed_provider_count": int(r["allowed_provider_count"] or 0),
            }
            for r in rows
        ]

    @_notifies(CHANGE_API_KEYS)
    async def set_api_key_expiry(
        self,
        key_id: int,
        expires_at: datetime | None,
        *,
        owner_user_id: int | None = None,
    ) -> bool:
        """Set when the key stops working (None: never); clears a pending
        renewal request and an earlier denial."""
        sql = (
            "UPDATE api_keys SET expires_at = ?, renewal_requested_at = NULL, "
            "renewal_denied_reason = NULL WHERE id = ?"
        )
        params: tuple[Any, ...] = (self._bind_time(expires_at), key_id)
        if owner_user_id is not None:
            sql += " AND owner_user_id = ?"
            params += (owner_user_id,)
        if await self._execute_rowcount(sql, params):
            return True
        return await self._key_exists(key_id, owner_user_id)

    @_notifies(CHANGE_API_KEYS)
    async def request_api_key_renewal(
        self, key_id: int, owner_user_id: int, when: datetime
    ) -> bool:
        return bool(
            await self._execute_rowcount(
                "UPDATE api_keys SET renewal_requested_at = ?, "
                "renewal_denied_reason = NULL WHERE id = ? AND owner_user_id = ?",
                (self._bind_time(when), key_id, owner_user_id),
            )
        ) or await self._key_exists(key_id, owner_user_id)

    @_notifies(CHANGE_API_KEYS)
    async def deny_api_key_renewal(self, key_id: int, reason: str | None) -> bool:
        return bool(
            await self._execute_rowcount(
                "UPDATE api_keys SET renewal_requested_at = NULL, "
                "renewal_denied_reason = ? WHERE id = ?",
                (reason or "denied", key_id),
            )
        ) or await self._key_exists(key_id, None)

    async def list_api_key_renewal_requests(self) -> list[dict[str, Any]]:
        return [
            k
            for k in await self._list_api_keys()
            if k["renewal_requested_at"] is not None
        ]

    @_notifies(CHANGE_API_KEYS)
    async def pause_api_key(
        self,
        key_id: int,
        *,
        by_user_id: int | None,
        locked: bool,
        reason: str | None,
        when: datetime,
    ) -> bool:
        """Pause the key. An owner's pause (*locked* false) never replaces
        an admin hold; callers check that first."""
        return bool(
            await self._execute_rowcount(
                "UPDATE api_keys SET paused_at = ?, paused_by_user_id = ?, "
                "pause_locked = ?, pause_reason = ? WHERE id = ?",
                (self._bind_time(when), by_user_id, int(locked), reason, key_id),
            )
        ) or await self._key_exists(key_id, None)

    @_notifies(CHANGE_API_KEYS)
    async def owner_set_pause(
        self, key_id: int, owner_user_id: int, *, paused: bool, when: datetime
    ) -> bool:
        """Pause or unpause *owner_user_id*'s own key unless an admin holds
        it; the check and the write are one statement, so a hold placed
        meanwhile is never lifted or replaced. False when the key is held."""
        if paused:
            sql = (
                "UPDATE api_keys SET paused_at = ?, paused_by_user_id = ?, "
                "pause_locked = 0, pause_reason = NULL "
                "WHERE id = ? AND owner_user_id = ? AND pause_locked = 0"
            )
            params: tuple[Any, ...] = (
                self._bind_time(when),
                owner_user_id,
                key_id,
                owner_user_id,
            )
        else:
            sql = (
                "UPDATE api_keys SET paused_at = NULL, paused_by_user_id = NULL, "
                "pause_reason = NULL "
                "WHERE id = ? AND owner_user_id = ? AND pause_locked = 0"
            )
            params = (key_id, owner_user_id)
        if await self._execute_rowcount(sql, params):
            return True
        # MySQL counts only changed rows: look before saying it is held.
        key = await self.get_api_key(key_id, owner_user_id=owner_user_id)
        return key is not None and not key["pause_locked"]

    @_notifies(CHANGE_API_KEYS)
    async def unpause_api_key(self, key_id: int) -> bool:
        return bool(
            await self._execute_rowcount(
                "UPDATE api_keys SET paused_at = NULL, paused_by_user_id = NULL, "
                "pause_locked = 0, pause_reason = NULL WHERE id = ?",
                (key_id,),
            )
        ) or await self._key_exists(key_id, None)

    @_notifies(CHANGE_API_KEYS)
    async def hold_user_api_keys(
        self, user_id: int, reason: str, *, by_user_id: int | None, when: datetime
    ) -> int:
        """Put an admin hold on every key *user_id* issued (replacing owner
        pauses); returns how many keys it touched."""
        return await self._execute_rowcount(
            "UPDATE api_keys SET paused_at = COALESCE(paused_at, ?), "
            "paused_by_user_id = ?, pause_locked = 1, pause_reason = ? "
            "WHERE owner_user_id = ? "
            "AND NOT (pause_locked = 1 AND COALESCE(pause_reason, '') = ?)",
            (self._bind_time(when), by_user_id, reason, user_id, reason),
        )

    @_notifies(CHANGE_API_KEYS)
    async def delete_api_key(self, key_id: int) -> None:
        await self._execute("DELETE FROM api_keys WHERE id = ?", (key_id,))

    @_notifies(CHANGE_API_KEYS)
    async def delete_owned_api_key(self, key_id: int, owner_user_id: int) -> bool:
        """Delete *key_id* only if *owner_user_id* issued it to themselves."""
        return bool(
            await self._execute_rowcount(
                "DELETE FROM api_keys WHERE id = ? AND owner_user_id = ?",
                (key_id, owner_user_id),
            )
        )

    async def set_api_key_hash(self, key_id: int, key_hash: str) -> None:
        """Replace a key's stored fingerprint (re-hashing with a new pepper, or
        upgrading a legacy SHA-256 one)."""
        await self._execute(
            "UPDATE api_keys SET key_hash = ? WHERE id = ?", (key_hash, key_id)
        )

    async def lookup_api_key(self, key_hash: str) -> dict[str, Any] | None:
        row = await self._select_one(
            "SELECT id, key_prefix, routing_mode, allow_fallback, session_affinity, "
            "locality, daily_spend_cap_usd, strict_pins, owner_user_id, "
            "daily_token_limit, requests_per_minute, expires_at, "
            "renewal_requested_at, renewal_denied_reason, paused_at, "
            "paused_by_user_id, pause_locked, pause_reason FROM api_keys "
            "WHERE key_hash = ?",
            (key_hash,),
        )
        if not row:
            return None
        # A paused or expired key is refused: it was not used.
        expires = _utc_datetime(row["expires_at"])
        if row["paused_at"] is None and (
            expires is None or expires > datetime.now(UTC)
        ):
            await self._execute(
                "UPDATE api_keys SET last_used_at = CURRENT_TIMESTAMP WHERE id = ?",
                (row["id"],),
            )
        return {
            "id": int(row["id"]),
            "key_prefix": row["key_prefix"],
            "routing_mode": row["routing_mode"],
            "allow_fallback": bool(row["allow_fallback"]),
            "session_affinity": _tristate(row["session_affinity"]),
            "locality": row["locality"],
            "daily_spend_cap_usd": row["daily_spend_cap_usd"],
            "strict_pins": bool(row["strict_pins"]),
            "owner_user_id": _int_or_none(row["owner_user_id"]),
            "daily_token_limit": _int_or_none(row["daily_token_limit"]),
            "requests_per_minute": _int_or_none(row["requests_per_minute"]),
            **_lifecycle(row),
        }

    async def touch_api_key(self, key_id: int) -> None:
        await self._execute(
            "UPDATE api_keys SET last_used_at = CURRENT_TIMESTAMP WHERE id = ?",
            (key_id,),
        )

    @_notifies(CHANGE_API_KEYS)
    async def set_api_key_model_pin(
        self, key_id: int, model_name: str, provider_id: int
    ) -> None:
        if self._dialect_name in ("mysql", "mariadb"):
            await self._execute(
                "INSERT INTO api_key_model_pins (api_key_id, model_name, provider_id) "
                "VALUES (?, ?, ?) "
                "ON DUPLICATE KEY UPDATE provider_id = VALUES(provider_id)",
                (key_id, model_name, provider_id),
            )
        elif self._dialect_name == "postgresql":
            await self._execute(
                "INSERT INTO api_key_model_pins (api_key_id, model_name, provider_id) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT (api_key_id, model_name) "
                "DO UPDATE SET provider_id = EXCLUDED.provider_id",
                (key_id, model_name, provider_id),
            )
        else:
            await self._execute(
                "INSERT INTO api_key_model_pins (api_key_id, model_name, provider_id) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT (api_key_id, model_name) "
                "DO UPDATE SET provider_id = excluded.provider_id",
                (key_id, model_name, provider_id),
            )

    @_notifies(CHANGE_API_KEYS)
    async def remove_api_key_model_pin(self, key_id: int, model_name: str) -> None:
        await self._execute(
            "DELETE FROM api_key_model_pins WHERE api_key_id = ? AND model_name = ?",
            (key_id, model_name),
        )

    async def get_api_key_decision_policy(self, key_id: int) -> dict[str, Any] | None:
        """The key's decision policy as stored (a JSON object), or None."""
        row = await self._select_one(
            "SELECT policy FROM api_key_decision_policies WHERE api_key_id = ?",
            (key_id,),
        )
        if not row:
            return None
        try:
            policy = json.loads(row["policy"])
        except TypeError, ValueError:
            logger.warning("Decision policy of API key %s is not JSON", key_id)
            return None
        return policy if isinstance(policy, dict) else None

    @_notifies(CHANGE_API_KEYS)
    async def set_api_key_decision_policy(
        self, key_id: int, policy: dict[str, Any]
    ) -> None:
        data = json.dumps(policy, ensure_ascii=False)
        if self._dialect_name in ("mysql", "mariadb"):
            await self._execute(
                "INSERT INTO api_key_decision_policies (api_key_id, policy) "
                "VALUES (?, ?) ON DUPLICATE KEY UPDATE policy = VALUES(policy), "
                "updated_at = CURRENT_TIMESTAMP",
                (key_id, data),
            )
        else:
            await self._execute(
                "INSERT INTO api_key_decision_policies (api_key_id, policy) "
                "VALUES (?, ?) ON CONFLICT (api_key_id) DO UPDATE SET "
                "policy = ?, updated_at = CURRENT_TIMESTAMP",
                (key_id, data, data),
            )

    @_notifies(CHANGE_API_KEYS)
    async def delete_api_key_decision_policy(self, key_id: int) -> bool:
        n = await self._execute_rowcount(
            "DELETE FROM api_key_decision_policies WHERE api_key_id = ?", (key_id,)
        )
        return n > 0

    async def list_api_key_model_pins(self, key_id: int) -> list[dict[str, Any]]:
        rows = await self._select_all(
            "SELECT p.model_name, p.provider_id, pr.name AS provider_name "
            "FROM api_key_model_pins p "
            "JOIN providers pr ON pr.id = p.provider_id "
            "WHERE p.api_key_id = ? "
            "ORDER BY p.model_name ASC",
            (key_id,),
        )
        return [
            {
                "model_name": r["model_name"],
                "provider_id": int(r["provider_id"]),
                "provider_name": r["provider_name"],
            }
            for r in rows
        ]

    async def get_api_key_access(self, key_id: int) -> dict[str, Any] | None:
        """What the key may use: ``{"restricted": bool, "models": [names],
        "groups": [{"id", "name"}]}``. Not restricted means any model, and
        then the lists are empty. None if there is no such key."""
        row = await self._select_one(
            "SELECT restrict_models FROM api_keys WHERE id = ?", (key_id,)
        )
        if row is None:
            return None
        rows = await self._select_all(
            "SELECT a.model_name, a.group_id, g.name AS group_name "
            "FROM api_key_allowed_models a "
            "LEFT JOIN model_groups g ON g.id = a.group_id "
            "WHERE a.api_key_id = ? "
            "ORDER BY a.model_name, g.name",
            (key_id,),
        )
        return {
            "restricted": bool(row["restrict_models"]),
            "models": [str(r["model_name"]) for r in rows if r["model_name"]],
            "groups": [
                {"id": int(r["group_id"]), "name": r["group_name"]}
                for r in rows
                if r["group_id"] is not None
            ],
        }

    @_notifies(CHANGE_API_KEYS)
    async def set_api_key_access(
        self,
        key_id: int,
        restricted: bool,
        models: list[str],
        group_ids: list[int],
    ) -> bool:
        """Replace what the key may use, in one transaction. Unrestricted
        keys keep no list. Returns whether the key exists."""
        sf = self._require_session_factory()
        async with sf() as session, session.begin():

            async def run(sql: str, *params: Any) -> None:
                stmt, bind = qmark(sql, *params)
                await session.execute(stmt, bind)

            stmt, bind = qmark("SELECT id FROM api_keys WHERE id = ?", key_id)
            if (await session.execute(stmt, bind)).first() is None:
                return False
            await run(
                "UPDATE api_keys SET restrict_models = ? WHERE id = ?",
                int(restricted),
                key_id,
            )
            await run("DELETE FROM api_key_allowed_models WHERE api_key_id = ?", key_id)
            if restricted:
                for name in dict.fromkeys(models):
                    await run(
                        "INSERT INTO api_key_allowed_models (api_key_id, model_name) "
                        "VALUES (?, ?)",
                        key_id,
                        name,
                    )
                for gid in dict.fromkeys(group_ids):
                    await run(
                        "INSERT INTO api_key_allowed_models (api_key_id, group_id) "
                        "VALUES (?, ?)",
                        key_id,
                        gid,
                    )
        return True

    async def get_api_key_provider_access(self, key_id: int) -> dict[str, Any] | None:
        """Which providers the key may use: ``{"restricted": bool,
        "providers": [{"id", "name"}]}``. Not restricted means any provider,
        and then the list is empty. None if there is no such key."""
        row = await self._select_one(
            "SELECT restrict_providers FROM api_keys WHERE id = ?", (key_id,)
        )
        if row is None:
            return None
        rows = await self._select_all(
            "SELECT ap.provider_id, p.name "
            "FROM api_key_allowed_providers ap "
            "JOIN providers p ON p.id = ap.provider_id "
            "WHERE ap.api_key_id = ? "
            "ORDER BY p.name, ap.provider_id",
            (key_id,),
        )
        return {
            "restricted": bool(row["restrict_providers"]),
            "providers": [
                {"id": int(r["provider_id"]), "name": r["name"]} for r in rows
            ],
        }

    @_notifies(CHANGE_API_KEYS)
    async def set_api_key_provider_access(
        self, key_id: int, restricted: bool, provider_ids: list[int]
    ) -> bool:
        """Replace the providers the key may use, in one transaction.
        Unrestricted keys keep no list. Returns whether the key exists."""
        sf = self._require_session_factory()
        async with sf() as session, session.begin():

            async def run(sql: str, *params: Any) -> None:
                stmt, bind = qmark(sql, *params)
                await session.execute(stmt, bind)

            stmt, bind = qmark("SELECT id FROM api_keys WHERE id = ?", key_id)
            if (await session.execute(stmt, bind)).first() is None:
                return False
            await run(
                "UPDATE api_keys SET restrict_providers = ? WHERE id = ?",
                int(restricted),
                key_id,
            )
            await run(
                "DELETE FROM api_key_allowed_providers WHERE api_key_id = ?", key_id
            )
            if restricted:
                for pid in dict.fromkeys(provider_ids):
                    await run(
                        "INSERT INTO api_key_allowed_providers "
                        "(api_key_id, provider_id) VALUES (?, ?)",
                        key_id,
                        pid,
                    )
        return True

    async def get_allow_unauthenticated(self) -> bool:
        row = await self._select_one(
            # Qualified so MySQL accepts the reserved word without quoting.
            "SELECT value FROM app_settings "
            "WHERE app_settings.key = 'allow_unauthenticated'"
        )
        if not row:
            # Fail closed: anonymous access is something to opt into.
            return False
        return str(row["value"]).lower() in ("1", "true", "yes", "on")

    @_notifies(CHANGE_AUTH_SETTINGS)
    async def set_allow_unauthenticated(self, allow: bool) -> None:
        val = "true" if allow else "false"
        if self._dialect_name in ("mysql", "mariadb"):
            await self._execute(
                "INSERT INTO app_settings (`key`, value) "
                "VALUES ('allow_unauthenticated', ?) "
                "ON DUPLICATE KEY UPDATE value = VALUES(value)",
                (val,),
            )
        elif self._dialect_name == "postgresql":
            await self._execute(
                'INSERT INTO app_settings ("key", value) '
                "VALUES ('allow_unauthenticated', ?) "
                'ON CONFLICT ("key") DO UPDATE SET value = EXCLUDED.value',
                (val,),
            )
        else:
            await self._execute(
                'INSERT INTO app_settings ("key", value) '
                "VALUES ('allow_unauthenticated', ?) "
                'ON CONFLICT ("key") DO UPDATE SET value = excluded.value',
                (val,),
            )

    async def get_app_setting(self, key: str) -> str | None:
        row = await self._select_one(
            "SELECT value FROM app_settings WHERE app_settings.key = ?", (key,)
        )
        return str(row["value"]) if row else None

    async def set_app_setting(self, key: str, value: str) -> None:
        if self._dialect_name in ("mysql", "mariadb"):
            await self._execute(
                "INSERT INTO app_settings (`key`, value) VALUES (?, ?) "
                "ON DUPLICATE KEY UPDATE value = VALUES(value)",
                (key, value),
            )
        elif self._dialect_name == "postgresql":
            await self._execute(
                'INSERT INTO app_settings ("key", value) VALUES (?, ?) '
                'ON CONFLICT ("key") DO UPDATE SET value = EXCLUDED.value',
                (key, value),
            )
        else:
            await self._execute(
                'INSERT INTO app_settings ("key", value) VALUES (?, ?) '
                'ON CONFLICT ("key") DO UPDATE SET value = excluded.value',
                (key, value),
            )

    async def add_app_setting(self, key: str, value: str) -> str:
        """Store *value* unless *key* already has one; return the stored value."""
        if self._dialect_name in ("mysql", "mariadb"):
            await self._execute(
                "INSERT IGNORE INTO app_settings (`key`, value) VALUES (?, ?)",
                (key, value),
            )
        else:
            await self._execute(
                'INSERT INTO app_settings ("key", value) VALUES (?, ?) '
                'ON CONFLICT ("key") DO NOTHING',
                (key, value),
            )
        stored = await self.get_app_setting(key)
        if stored:
            return stored
        # An empty value was stored before: replace it.
        await self.set_app_setting(key, value)
        return value


def _lifecycle(row: Mapping[str, Any]) -> dict[str, Any]:
    """A key's expiry, renewal request and pause, as stored."""
    return {
        "expires_at": _utc_datetime(row["expires_at"]),
        "renewal_requested_at": _utc_datetime(row["renewal_requested_at"]),
        "renewal_denied_reason": row["renewal_denied_reason"],
        "paused_at": _utc_datetime(row["paused_at"]),
        "paused_by_user_id": _int_or_none(row["paused_by_user_id"]),
        "pause_locked": bool(row["pause_locked"]),
        "pause_reason": row["pause_reason"],
    }


def _int_or_none(value: Any) -> int | None:
    return None if value is None else int(value)
