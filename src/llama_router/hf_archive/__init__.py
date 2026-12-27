"""A permanent archive of Hugging Face models, served as an ``HF_ENDPOINT``."""

from __future__ import annotations

import os

from ..config import settings
from .archive import Archive
from .hub import HubClient
from .store import ArchiveStore

DEFAULT_UPSTREAM = "https://huggingface.co"


def archive_from_settings() -> Archive:
    upstream = (
        settings.hf_archive_upstream.strip()
        or os.environ.get("HF_ENDPOINT", "").strip()
        or DEFAULT_UPSTREAM
    )
    return Archive(
        ArchiveStore(settings.hf_archive_dir),
        HubClient(upstream),
        token=settings.hf_archive_token.strip(),
        revalidate_seconds=settings.hf_archive_revalidate_seconds,
        min_free_bytes=settings.hf_archive_min_free_bytes,
    )
