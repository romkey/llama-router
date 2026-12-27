"""Requests to the Hugging Face Hub."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from .. import __version__

logger = logging.getLogger(__name__)

_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
# Headers that tell huggingface_hub and transformers why a request failed.
_ERROR_HEADERS = ("x-error-code", "x-error-message", "x-repo-commit", "retry-after")
_MAX_TREE_PAGES = 1000
# Names the archive a request came through, so one whose upstream leads back
# to itself answers with an error instead of asking itself forever.
LOOP_HEADER = "X-Llama-Router-Archive"


class HubError(Exception):
    """The Hub refused a request, or could not be reached (status 502)."""

    def __init__(
        self, status: int, message: str, headers: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = {
            k: v for k, v in (headers or {}).items() if k.lower() in _ERROR_HEADERS
        }

    @property
    def refused_access(self) -> bool:
        return self.status in (401, 403)


def _error(resp: httpx.Response) -> HubError:
    message = resp.headers.get("x-error-message") or f"Hugging Face: {resp.status_code}"
    return HubError(resp.status_code, message, resp.headers)


def auth(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


class HubClient:
    def __init__(
        self, base_url: str, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.archive_id = uuid.uuid4().hex
        # httpx drops Authorization when a redirect leaves the host, so a
        # token never reaches the CDN.
        self.http = httpx.AsyncClient(
            base_url=self.base_url,
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=10.0),
            # A snapshot download asks for several files at once.
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=20),
            headers={
                "User-Agent": f"llama-router/{__version__}",
                # Sizes, ranges and hashes are of the plain bytes.
                "Accept-Encoding": "identity",
                LOOP_HEADER: self.archive_id,
            },
            transport=transport,
        )

    async def close(self) -> None:
        await self.http.aclose()

    def own_url(self, url: str) -> bool:
        a, b = urlsplit(url), urlsplit(self.base_url)
        return (a.scheme, a.netloc) == (b.scheme, b.netloc)

    async def _json(self, url: str, token: str | None) -> tuple[Any, httpx.Response]:
        try:
            resp = await self.http.get(url, headers=auth(token))
        except httpx.HTTPError as exc:
            raise HubError(502, f"Hugging Face is unreachable: {exc}") from exc
        if resp.status_code != 200:
            raise _error(resp)
        try:
            return resp.json(), resp
        except ValueError as exc:
            raise HubError(502, "Hugging Face sent an unreadable reply") from exc

    async def info(self, repo: str, revision: str, token: str | None) -> dict[str, Any]:
        url = f"/api/models/{repo}/revision/{quote(revision, safe='')}"
        data, _ = await self._json(url, token)
        if not isinstance(data, dict) or not isinstance(data.get("sha"), str):
            raise HubError(502, "Hugging Face sent model info without a commit")
        return data

    async def tree(
        self, repo: str, commit: str, token: str | None
    ) -> list[dict[str, Any]]:
        """Every file of a commit, following the listing's pages."""
        url = f"/api/models/{repo}/tree/{commit}?recursive=true&expand=false"
        items: list[dict[str, Any]] = []
        for _ in range(_MAX_TREE_PAGES):
            page, resp = await self._json(url, token)
            if not isinstance(page, list):
                raise HubError(502, "Hugging Face sent an unreadable file list")
            items.extend(i for i in page if isinstance(i, dict))
            following = _NEXT.search(resp.headers.get("link", ""))
            if following is None:
                return items
            url = urljoin(str(resp.url), following[1])
            if not self.own_url(url):
                raise HubError(502, "Hugging Face's file list continues elsewhere")
        raise HubError(502, "Hugging Face's file list does not end")

    async def refs(self, repo: str, token: str | None) -> dict[str, Any]:
        data, _ = await self._json(f"/api/models/{repo}/refs", token)
        if not isinstance(data, dict):
            raise HubError(502, "Hugging Face sent an unreadable list of branches")
        return data

    @staticmethod
    def file_url(repo: str, commit: str, path: str) -> str:
        return f"/{repo}/resolve/{commit}/{quote(path)}"

    async def check_readable(
        self, repo: str, commit: str, path: str, token: str | None
    ) -> None:
        """Raise the Hub's refusal if *token* may not download *path*."""
        try:
            resp = await self.http.head(
                self.file_url(repo, commit, path),
                headers=auth(token),
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            raise HubError(502, f"Hugging Face is unreachable: {exc}") from exc
        if resp.status_code >= 400:
            raise _error(resp)

    @asynccontextmanager
    async def stream(
        self,
        url: str,
        token: str | None,
        *,
        method: str = "GET",
        headers: Mapping[str, str] | None = None,
        content: bytes | None = None,
        follow_redirects: bool = True,
    ) -> AsyncIterator[httpx.Response]:
        """A response whose body has not been read. Errors raise HubError."""
        request = self.http.build_request(
            method, url, headers={**(headers or {}), **auth(token)}, content=content
        )
        try:
            resp = await self.http.send(
                request, stream=True, follow_redirects=follow_redirects
            )
        except httpx.HTTPError as exc:
            raise HubError(502, f"Hugging Face is unreachable: {exc}") from exc
        try:
            if resp.status_code >= 400:
                raise _error(resp)
            yield resp
        finally:
            await resp.aclose()
