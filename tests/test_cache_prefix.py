"""Models pulled through the removed Ollama registry cache keep their names."""

from __future__ import annotations

import pytest

from llama_router.config import settings
from llama_router.provider_manager import ProviderManager


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        ("192.168.1.50:9300/library/llama3.2:latest", "llama3.2:latest"),
        ("192.168.1.50:9300/org/model:q8", "org/model:q8"),
        ("127.0.0.1:9300/library/llama3.2:latest", "llama3.2:latest"),
        ("registry.example:5000/library/llama3.2", None),
        ("hf.co/org/model", None),
        ("llama3.2", None),
    ],
)
def test_cache_prefix_is_hidden(
    monkeypatch: pytest.MonkeyPatch, stored: str, shown: str | None
) -> None:
    monkeypatch.setattr(settings, "cache_external_host", "192.168.1.50")
    monkeypatch.setattr(settings, "cache_port", 9300)
    monkeypatch.setattr(ProviderManager, "_cached_prefixes", None)
    assert ProviderManager._strip_cache_prefix(stored) == (shown or stored)
