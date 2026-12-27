"""Workers that dashboard users register for themselves.

``workers`` gains its owner (null: added by an admin, for everyone), whether
the owner shares it (``private``, ``requested``, ``approved`` or ``declined``)
and whether admins are still to be emailed about it.
``providers.private_to_user_id`` names the only user who may see and use a
provider; null means everyone. It is set on an unshared worker's providers.

Revision ID: 043_user_workers
Revises: 042_catalog_changes
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "043_user_workers"
down_revision = "042_catalog_changes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    cols = {c["name"] for c in inspector.get_columns("workers")}
    if "owner_user_id" not in cols:
        op.add_column(
            "workers", sa.Column("owner_user_id", sa.Integer(), nullable=True)
        )
    if "sharing" not in cols:
        op.add_column(
            "workers",
            sa.Column(
                "sharing", sa.String(10), nullable=False, server_default="private"
            ),
        )
    if "notice_pending" not in cols:
        op.add_column(
            "workers",
            sa.Column(
                "notice_pending", sa.Integer(), nullable=False, server_default="0"
            ),
        )
    if "private_to_user_id" not in {
        c["name"] for c in inspector.get_columns("providers")
    }:
        op.add_column(
            "providers", sa.Column("private_to_user_id", sa.Integer(), nullable=True)
        )


def downgrade() -> None:
    # Without the column nothing would hide them: private providers go, rather
    # than being offered to everyone.
    op.execute(
        "DELETE FROM workers WHERE owner_user_id IS NOT NULL AND sharing <> 'approved'"
    )
    # SQLite does not cascade during a migration, and reuses ids.
    for table in ("provider_models", "provider_addresses", "benchmarks"):
        op.execute(
            f"DELETE FROM {table} WHERE provider_id IN "  # noqa: S608 - fixed names
            "(SELECT id FROM providers WHERE private_to_user_id IS NOT NULL)"
        )
    op.execute("DELETE FROM providers WHERE private_to_user_id IS NOT NULL")
    with op.batch_alter_table("providers") as batch:
        batch.drop_column("private_to_user_id")
    with op.batch_alter_table("workers") as batch:
        batch.drop_column("notice_pending")
        batch.drop_column("sharing")
        batch.drop_column("owner_user_id")
