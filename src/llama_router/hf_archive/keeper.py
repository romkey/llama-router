"""Looking after the archive: what it holds, whether it is intact, whole models.

The dashboard's Archive page is a view of this.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .archive import Archive
from .hub import HubError
from .store import Entry, NotArchivedError, Snapshot, is_commit

logger = logging.getLogger(__name__)

CHECK_EVERY_SECONDS = 24 * 3600.0
# Every blob is read back and compared with its hash about this often.
RECHECK_AFTER_SECONDS = 30 * 24 * 3600.0
FIRST_CHECK_SECONDS = 300.0


class NoRoomError(RuntimeError):
    """The disk is too full to archive a file."""


class BusyError(RuntimeError):
    """The archive is doing something that rules out what was asked."""


@dataclass
class Job:
    """Archiving every file of one version of a model."""

    repo: str
    revision: str
    status: str = "running"  # running, done or failed
    files: int = 0
    files_done: int = 0
    bytes: int = 0
    bytes_done: int = 0
    current: str = ""
    error: str = ""


class Keeper:
    def __init__(self, archive: Archive, *, token: str = "") -> None:
        self.archive = archive
        self.store = archive.store
        # For whole models an administrator asks for.
        self._token = token or None
        self._jobs: dict[tuple[str, str], Job] = {}
        self._loop: asyncio.Task[None] | None = None
        self._checking = asyncio.Lock()
        self._unreadable: set[str] = set()
        self._asking: str | None = None  # the model being asked about
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self) -> None:
        self._loop = asyncio.create_task(self._run())

    async def stop(self) -> None:
        tasks = [*self._tasks, *((self._loop,) if self._loop else ())]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._loop = None

    def _spawn(self, coro: Any) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # --- the regular check --------------------------------------------------

    async def _run(self) -> None:
        await asyncio.sleep(FIRST_CHECK_SECONDS)
        while True:
            try:
                await self.check()
            except Exception:
                logger.exception("Checking the Hugging Face archive failed")
            await asyncio.sleep(CHECK_EVERY_SECONDS)

    async def check(self, *, everything: bool = False) -> None:
        """Ask the Hub about each model, then read back blobs that are due
        (or all of them)."""
        if self._checking.locked():
            raise BusyError("a check is already running")
        async with self._checking:
            for repo in await asyncio.to_thread(self.store.repos):
                self._asking = repo
                try:
                    await self._check_repo(repo)
                except Exception:
                    # Go on to the other models, and to the files.
                    logger.exception("Checking %s in the archive failed", repo)
                finally:
                    self._asking = None
            await asyncio.to_thread(self.store.retry_repairs)
            before = time.time() - (0 if everything else RECHECK_AFTER_SECONDS)
            for oid in await asyncio.to_thread(self.store.blobs_to_check, before):
                try:
                    whole = await asyncio.to_thread(self.store.check_blob, oid)
                except OSError as exc:
                    # Perhaps a failing disk: say so, and check the others.
                    logger.error("Archived file %s cannot be read: %s", oid, exc)
                    self._unreadable.add(oid)
                    continue
                self._unreadable.discard(oid)
                if not whole:
                    logger.error(
                        "Archived file %s no longer matches its hash; moved to "
                        "the archive's damaged folder",
                        oid,
                    )

    async def _check_repo(self, repo: str) -> None:
        """Record new versions and whether the Hub still offers the model."""
        token = self._token
        code, message = 200, ""
        try:
            info = await self.archive.hub.info(repo, "main", token)
            commit = str(info["sha"])
            if is_commit(commit):
                snap = await asyncio.to_thread(self.store.snapshot, repo, commit)
                if snap is None:
                    tree = await self.archive.hub.tree(repo, commit, token)
                    snap = await asyncio.to_thread(
                        self.store.save_snapshot, repo, commit, info, tree
                    )
                if info.get("gated") or info.get("private"):
                    smallest = min(
                        snap.files.values(), key=lambda e: e.size, default=None
                    )
                    if smallest is not None:
                        await self.archive.hub.check_readable(
                            repo, commit, smallest.path, token
                        )
                if "main" in await asyncio.to_thread(self.store.refs, repo):
                    await asyncio.to_thread(self.store.record_ref, repo, "main", commit)
        except HubError as exc:
            if exc.status >= 500 or exc.status == 429:
                return  # says nothing about the model
            code, message = exc.status, exc.message
        await asyncio.to_thread(self.store.set_status, repo, code, message)

    def start_check(self) -> None:
        if self._checking.locked():
            raise BusyError("a check is already running")

        async def run() -> None:
            with contextlib.suppress(BusyError):
                await self.check(everything=True)

        self._spawn(run())

    # --- whole models -------------------------------------------------------

    def archive_all(self, repo: str, revision: str = "main") -> Job:
        """Start archiving every file of a version, unless already doing so."""
        key = (repo, revision)
        job = self._jobs.get(key)
        if job is None or job.status != "running":
            job = self._jobs[key] = Job(repo, revision)
            self._spawn(self._archive_all(job))
        return job

    async def _archive_all(self, job: Job) -> None:
        try:
            snap = await self.archive.resolve(job.repo, job.revision, self._token)
            files = sorted(snap.files.values(), key=lambda e: e.size)
            job.files, job.bytes = len(files), sum(e.size for e in files)
            for entry in files:
                job.current = entry.path
                await self._fetch(snap, entry)
                job.files_done += 1
                job.bytes_done += entry.size
            job.status = "done"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job.status, job.error = "failed", str(exc) or type(exc).__name__
            logger.warning("Archiving all of %s failed: %s", job.repo, exc)
        finally:
            job.current = ""

    async def _fetch(
        self,
        snap: Snapshot,
        entry: Entry,
        on_bytes: Callable[[int], None] | None = None,
    ) -> None:
        """Archive one file unless it is archived already."""
        if await self.archive.archived(snap, entry):
            return
        download = await self.archive.download(snap, entry, self._token)
        if download is None:
            raise NoRoomError("there is too little free disk space")
        watcher = asyncio.create_task(download.watch(on_bytes)) if on_bytes else None
        try:
            await download.wait_finished()
        finally:
            if watcher is not None:
                watcher.cancel()
        if not await self.archive.archived(snap, entry):
            raise HubError(502, f"{entry.path} was removed from the archive")

    # --- the router's own downloads -----------------------------------------

    async def select(
        self, repo: str, pattern: str, revision: str | None
    ) -> tuple[Snapshot, list[Entry]]:
        """The files of a version that match a pattern, as ``hf download
        --include`` would choose them."""
        snap = await self.archive.resolve(repo, revision or "main", self._token)
        if pattern.endswith("/"):
            pattern += "*"
        return snap, [
            entry
            for path, entry in sorted(snap.files.items())
            if fnmatch.fnmatchcase(path, pattern)
        ]

    async def copy_out(
        self,
        snap: Snapshot,
        entries: list[Entry],
        target: Path,
        on_percent: Callable[[int], None],
    ) -> list[Path]:
        """Archive the files and put them under *target*, without using the
        disk space twice where the file system allows."""
        total = sum(e.size for e in entries) or 1
        done = 0
        paths = []
        for entry in entries:
            before = done
            await self._fetch(
                snap,
                entry,
                lambda n, before=before: on_percent(  # type: ignore[misc]
                    (before + n) * 100 // total
                ),
            )
            done += entry.size
            on_percent(done * 100 // total)
            path = target / entry.path
            await asyncio.to_thread(self.store.export, entry, path)
            paths.append(path)
        return paths

    # --- changes ------------------------------------------------------------

    async def pin(self, repo: str, ref: str, commit: str | None) -> None:
        await asyncio.to_thread(self.store.set_pin, repo, ref, commit)
        self.archive.forget_answers()

    async def remove(self, repo: str, commit: str | None) -> int:
        jobs = (j for j in self._jobs.values() if j.status == "running")
        if self.archive.downloading(repo) or any(j.repo == repo for j in jobs):
            raise BusyError("files of this model are being downloaded")
        if self._asking == repo:
            raise BusyError("this model is being checked; try again in a moment")
        if repo in self.archive.deleting:
            raise BusyError("this model is being deleted")
        self.archive.deleting.add(repo)
        untouched = False
        try:
            return await asyncio.to_thread(self.store.remove, repo, commit)
        except NotArchivedError, ValueError:
            untouched = True  # refused before anything was deleted
            raise
        finally:
            if not untouched:
                self.archive.deletions[repo] += 1
            self.archive.deleting.discard(repo)
            self.archive.forget_answers()

    # --- the page -----------------------------------------------------------

    async def overview(self) -> dict[str, Any]:
        def look() -> dict[str, Any]:
            return {
                "models": [self._describe(r) for r in self.store.repos()],
                "used_bytes": self.store.used_bytes(),
                "free_bytes": self.store.free_bytes(),
                "damaged": self.store.damaged(),
                "directory": str(self.store.root),
            }

        return {
            **await asyncio.to_thread(look),
            "min_free_bytes": self.archive.min_free_bytes,
            "unreadable": len(self._unreadable),
            "checking": self._checking.locked(),
            "jobs": [asdict(j) for j in self._jobs.values()],
        }

    def _describe(self, repo: str) -> dict[str, Any]:
        refs = self.store.refs(repo)
        meaning: dict[str, list[str]] = {}
        # When each version was first seen, then how far back in the history.
        seen: dict[str, tuple[int, int]] = {}
        pins = {}
        for ref in refs:
            for i, (commit, at) in enumerate(self.store.ref_visits(repo, ref)):
                seen[commit] = max((at, -i), seen.get(commit, (0, 0)))
                if i == 0:
                    meaning.setdefault(commit, []).append(ref)
            if (pinned := self.store.pin(repo, ref)) is not None:
                pins[ref] = pinned
        snaps = [s for c in self.store.commits(repo) if (s := self._snap(repo, c))]
        snaps.sort(key=lambda s: seen.get(s.commit, (0, 0)), reverse=True)
        archived = {s.commit: self.store.archived_paths(s) for s in snaps}
        versions = [
            {
                "commit": s.commit,
                "refs": meaning.get(s.commit, []),
                "seen_at": seen[s.commit][0] if s.commit in seen else None,
                "files": len(s.files),
                "files_archived": len(archived[s.commit]),
                "bytes": sum(e.size for e in s.files.values()),
                "bytes_archived": sum(s.files[p].size for p in archived[s.commit]),
                "complete": len(archived[s.commit]) == len(s.files),
            }
            for s in snaps
            # Versions only heard of, never downloaded, except the newest.
            if archived[s.commit] or s.commit in meaning
        ]
        return {
            "repo": repo,
            "versions": versions,
            "pins": pins,
            "status": self.store.status(repo),
            "vanished": self._vanished(repo, snaps, archived),
        }

    def _snap(self, repo: str, commit: str) -> Snapshot | None:
        return self.store.snapshot(repo, commit)

    def _vanished(
        self, repo: str, snaps: list[Snapshot], archived: dict[str, set[str]]
    ) -> list[str]:
        """Archived files that the newest version of ``main`` no longer has:
        a takedown can look like an ordinary update."""
        history = self.store.ref_history(repo, "main")
        newest = next((s for s in snaps if history and s.commit == history[0]), None)
        if newest is None:
            return []
        earlier = set().union(*(archived[c] for c in history[1:] if c in archived))
        return sorted(earlier - newest.files.keys())


__all__ = ["BusyError", "Job", "Keeper", "NoRoomError", "NotArchivedError"]
