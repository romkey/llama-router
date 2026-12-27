"""Downloads into the archive, readable while they run.

One :class:`Download` fetches each file however many clients ask for it. It
belongs to the archive, not to the client that started it: when that client
disconnects the download finishes anyway.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, BinaryIO

import httpx

from .hub import HubClient, HubError
from .store import ArchiveStore, Entry, hasher_for

logger = logging.getLogger(__name__)

# Bytes gathered before a write, so a large file costs few thread hops.
FLUSH_BYTES = 1024 * 1024
# ...or this long, so a client on a slow link does not time out waiting.
FLUSH_SECONDS = 1.0
READ_BYTES = 1024 * 1024
ATTEMPTS = 5
# Until a client has been answered, which it does not wait for long.
FIRST_ATTEMPTS = 2
RETRY_SECONDS = 1.0


class DownloadError(Exception):
    """The file did not arrive whole and correct."""


class Download:
    def __init__(
        self,
        store: ArchiveStore,
        hub: HubClient,
        repo: str,
        commit: str,
        entry: Entry,
        token: str | None,
    ) -> None:
        self.entry = entry
        self.repo = repo
        self.commit = commit
        self.written = 0
        self.error: BaseException | None = None
        self.verified = False
        self.corrupt = False  # what arrived was not the file
        # The versions this file was asked for in, to list it under each.
        self.places: list[tuple[str, str, Entry]] = [(repo, commit, entry)]
        self._store = store
        self._hub = hub
        self._token = token
        self._part = store.part_path(entry.oid)
        self._tick = asyncio.Event()
        self._started = False

    # --- progress -----------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.verified or self.error is not None

    @property
    def readable(self) -> int:
        """Bytes clients may have. The last one waits for the hash to match, so
        a client never takes a corrupt file for a complete one."""
        if self.verified:
            return self.entry.size
        return max(0, min(self.written, self.entry.size - 1))

    @property
    def remaining(self) -> int:
        return max(0, self.entry.size - self.written)

    def _notify(self) -> None:
        tick, self._tick = self._tick, asyncio.Event()
        tick.set()

    async def wait_started(self) -> None:
        """Until there are bytes to serve; raises why there will be none."""
        while not self._started and not self.finished:
            await self._tick.wait()
        if self.error is not None and not self._started:
            raise self.error

    async def wait_finished(self) -> None:
        """Until the file is stored; raises why it was not."""
        while not self.finished:
            await self._tick.wait()
        if self.error is not None:
            raise self.error

    async def watch(self, on_bytes: Callable[[int], None]) -> None:
        """Report the bytes stored so far, whenever there are more."""
        while not self.finished:
            on_bytes(self.written)
            await self._tick.wait()

    # --- writing ------------------------------------------------------------

    async def run(self) -> None:
        """Fetch, verify and store the file. Failures end up in ``error``."""
        try:
            await self._run()
        except asyncio.CancelledError:
            self.error = DownloadError("the router is shutting down")
            raise
        except (HubError, DownloadError, OSError) as exc:
            self.error = exc
            logger.warning(
                "Archiving %s %s failed: %s", self.repo, self.entry.path, exc
            )
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
                await asyncio.to_thread(self._store.discard_part, self.entry.oid)
        except Exception as exc:
            self.error = exc
            raise
        finally:
            self._notify()

    async def _run(self) -> None:
        entry = self.entry
        hasher = await self._reuse_part()
        if self.written == entry.size and hasher.hexdigest() != entry.oid:
            # Whole but wrong, and nobody has been sent any of it yet.
            await asyncio.to_thread(self._store.discard_part, entry.oid)
            self.written = 0
            hasher = hasher_for(entry.oid, entry.size)
        failures = 0
        have_part = self.written > 0  # an empty file still needs one
        while self.written < entry.size or not have_part:
            before = self.written
            try:
                hasher = await self._fetch(hasher)
                have_part = True
            except (HubError, httpx.HTTPError, DownloadError) as exc:
                if isinstance(exc, HubError) and exc.status < 500:
                    raise
                failures = 1 if self.written > before else failures + 1
                if failures >= (ATTEMPTS if self._started else FIRST_ATTEMPTS):
                    raise DownloadError(f"gave up: {exc}") from exc
                logger.info(
                    "Resuming %s %s at byte %d: %s",
                    self.repo,
                    entry.path,
                    self.written,
                    exc,
                )
                await asyncio.sleep(RETRY_SECONDS * 2 ** (failures - 1))
        if self.written != entry.size or hasher.hexdigest() != entry.oid:
            self.corrupt = True
            await asyncio.to_thread(self._store.discard_part, entry.oid)
            raise DownloadError("the file does not match its hash; discarded")
        await asyncio.to_thread(self._store.commit_part, entry.oid)
        for place in self.places:  # may grow meanwhile
            await asyncio.to_thread(self._store.link, *place)
        self.verified = True
        logger.info(
            "Archived %s %s (%d bytes, %s)",
            self.repo,
            entry.path,
            entry.size,
            entry.oid[:12],
        )

    async def _reuse_part(self) -> Any:
        """Continue a download an earlier run left unfinished."""
        hasher = hasher_for(self.entry.oid, self.entry.size)

        def load() -> int:
            try:
                size = self._part.stat().st_size
            except FileNotFoundError:
                return 0
            if size > self.entry.size:
                self._part.unlink()
                return 0
            with self._part.open("rb") as fh:
                while chunk := fh.read(8 * READ_BYTES):
                    hasher.update(chunk)
            return size

        self.written = await asyncio.to_thread(load)
        return hasher

    async def _fetch(self, hasher: Any) -> Any:
        """One request, appending what it sends. Returns the hash so far."""
        url = self._hub.file_url(self.repo, self.commit, self.entry.path)
        headers = {"Range": f"bytes={self.written}-"} if self.written else {}
        async with self._hub.stream(url, self._token, headers=headers) as resp:
            if self.written and resp.status_code != 206:
                # The range was ignored: begin again.
                self.written = 0
                hasher = hasher_for(self.entry.oid, self.entry.size)
            fh = await asyncio.to_thread(
                self._part.open, "ab" if self.written else "wb"
            )
            try:
                self._start()
                await self._copy(resp, fh, hasher)
            finally:
                await asyncio.to_thread(fh.close)
        if self.written < self.entry.size:
            raise DownloadError("the connection closed early")
        return hasher

    def _start(self) -> None:
        self._started = True
        self._notify()

    async def _copy(self, resp: httpx.Response, fh: BinaryIO, hasher: Any) -> None:
        buffer = bytearray()
        flushed_at = time.monotonic()

        def write(data: bytes) -> None:
            fh.write(data)
            fh.flush()
            hasher.update(data)

        async def flush() -> None:
            nonlocal flushed_at
            if buffer:
                data = bytes(buffer)
                buffer.clear()
                await asyncio.to_thread(write, data)
                self.written += len(data)
                self._notify()
            flushed_at = time.monotonic()

        try:
            async for chunk in resp.aiter_bytes():
                buffer += chunk
                if self.written + len(buffer) > self.entry.size:
                    self.corrupt = True
                    await asyncio.to_thread(self._store.discard_part, self.entry.oid)
                    raise HubError(422, "Hugging Face sent more than the file's size")
                if (
                    len(buffer) >= FLUSH_BYTES
                    or time.monotonic() - flushed_at >= FLUSH_SECONDS
                ):
                    await flush()
        except httpx.HTTPError:
            await flush()  # keep what arrived; the next attempt resumes there
            raise
        await flush()

    # --- reading ------------------------------------------------------------

    def open(self) -> BinaryIO:
        """The file, wherever it is by now. An open handle survives the move
        from ``incoming`` to ``blobs``."""
        try:
            return self._part.open("rb")
        except FileNotFoundError:
            blob: Path = self._store.blob_path(self.entry.oid)
            return blob.open("rb")

    async def read(self, start: int, end: int) -> AsyncIterator[bytes]:
        """Bytes ``start`` up to ``end`` (exclusive), as they arrive."""
        if start >= end:
            return
        fh = await asyncio.to_thread(self.open)

        def read_at(offset: int, count: int) -> bytes:
            fh.seek(offset)
            return fh.read(count)

        try:
            position = start
            while position < end:
                tick = self._tick
                available = min(self.readable, end) - position
                if available > 0:
                    data = await asyncio.to_thread(
                        read_at, position, min(available, READ_BYTES)
                    )
                    if not data:
                        raise DownloadError("the download started over")
                    position += len(data)
                    yield data
                elif self.error is not None:
                    raise DownloadError(str(self.error))
                else:
                    await tick.wait()
        finally:
            await asyncio.to_thread(fh.close)
