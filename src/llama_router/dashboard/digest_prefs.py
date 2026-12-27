"""The signed-in user's email digest settings, for the Account page."""

from __future__ import annotations

from typing import Any

from .. import mailer
from ..catalog_changes import FREQUENCIES
from ..config import settings
from . import deps


async def digest_ctx(user_id: int) -> dict[str, Any]:
    """Template context; ``digest`` is None for someone without an account."""
    row = await deps.get_db().get_dashboard_user_by_id(user_id)
    if row is None:
        return {"digest": None}
    return {
        "digest": {
            "frequency": row["digest_frequency"],
            "frequencies": FREQUENCIES,
            "email": row["digest_email"] or row["email"] or "",
            "available": mailer.configured(),
            "hour": f"{settings.digest_hour:02d}:00",
        }
    }
