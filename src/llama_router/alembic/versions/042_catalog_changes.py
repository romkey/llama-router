"""Changes to the providers and models on offer, and who is emailed them.

``catalog_changes`` holds one row per provider or model that came, went or
was renamed; ``catalog_snapshot`` the single row they are found by comparing
against. ``dashboard_users`` gains each user's digest frequency, the address
to send to (null: the account's own) and up to when they have been told.

Revision ID: 042_catalog_changes
Revises: 041_api_key_provider_access
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

revision = "042_catalog_changes"
down_revision = "041_api_key_provider_access"
branch_labels = None
depends_on = None

_LONG_TEXT = sa.Text().with_variant(mysql.LONGTEXT(), "mysql", "mariadb")

_USER_COLUMNS = ("digest_frequency", "digest_email", "digest_sent_through")


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    tables = set(inspector.get_table_names())
    if "catalog_changes" not in tables:
        op.create_table(
            "catalog_changes",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("at", sa.DateTime(), nullable=False),
            sa.Column("kind", sa.String(20), nullable=False),
            sa.Column("provider_name", sa.Text(), nullable=False),
            sa.Column("previous_name", sa.Text(), nullable=True),
            sa.Column("model_name", sa.Text(), nullable=True),
        )
        op.create_index("idx_catalog_changes_at", "catalog_changes", ["at"])
    if "catalog_snapshot" not in tables:
        op.create_table(
            "catalog_snapshot",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
            sa.Column("data", _LONG_TEXT, nullable=False),
        )
    cols = {c["name"] for c in inspector.get_columns("dashboard_users")}
    if "digest_frequency" not in cols:
        op.add_column(
            "dashboard_users",
            sa.Column(
                "digest_frequency",
                sa.String(10),
                nullable=False,
                server_default="none",
            ),
        )
    if "digest_email" not in cols:
        op.add_column(
            "dashboard_users", sa.Column("digest_email", sa.String(254), nullable=True)
        )
    if "digest_sent_through" not in cols:
        op.add_column(
            "dashboard_users",
            sa.Column("digest_sent_through", sa.DateTime(), nullable=True),
        )


def downgrade() -> None:
    with op.batch_alter_table("dashboard_users") as batch:
        for name in reversed(_USER_COLUMNS):
            batch.drop_column(name)
    op.drop_table("catalog_snapshot")
    op.drop_index("idx_catalog_changes_at", table_name="catalog_changes")
    op.drop_table("catalog_changes")
