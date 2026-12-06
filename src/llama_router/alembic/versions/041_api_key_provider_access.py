"""API keys limited to chosen providers.

``api_keys.restrict_providers`` (0/1) says whether the key is limited at
all, so a limited key whose last allowed provider is deleted can use
nothing rather than everything. ``api_key_allowed_providers`` holds the
providers it may use. A limited key is never routed anywhere else: when
none of its providers can serve a request, the request is refused.

Revision ID: 041_api_key_provider_access
Revises: 040_shared_user_groups
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "041_api_key_provider_access"
down_revision = "040_shared_user_groups"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    cols = {c["name"] for c in inspector.get_columns("api_keys")}
    if "restrict_providers" not in cols:
        op.add_column(
            "api_keys",
            sa.Column(
                "restrict_providers",
                sa.Integer(),
                nullable=False,
                server_default="0",
            ),
        )
    if "api_key_allowed_providers" not in set(inspector.get_table_names()):
        op.create_table(
            "api_key_allowed_providers",
            sa.Column("id", sa.Integer(), autoincrement=True, primary_key=True),
            sa.Column(
                "api_key_id",
                sa.Integer(),
                sa.ForeignKey("api_keys.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "provider_id",
                sa.Integer(),
                sa.ForeignKey("providers.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.UniqueConstraint(
                "api_key_id",
                "provider_id",
                name="uq_api_key_allowed_providers",
            ),
        )
        op.create_index(
            "ix_api_key_allowed_providers_api_key_id",
            "api_key_allowed_providers",
            ["api_key_id"],
        )


def downgrade() -> None:
    op.drop_table("api_key_allowed_providers")
    with op.batch_alter_table("api_keys") as batch:
        batch.drop_column("restrict_providers")
