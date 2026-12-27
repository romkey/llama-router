"""What the archive knows and does, apart from HTTP.

While the Hub answers, a branch means what the Hub says it means. When the
Hub refuses, has lost the model or cannot be reached, it means the last commit
that was archived. Archived files are served to every client: whether the Hub
would still let that client have them is not asked.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Callable, Coroutine
from typing import Any

from ..background import spawn
from .download import Download, DownloadError
from .hub import HubClient, HubError
from .store import ArchiveStore, Entry, Snapshot, is_commit, validate_ref, validate_repo

logger = logging.getLogger(__name__)

# huggingface_hub gives up on metadata after 10 seconds. With something
# archived to offer, answer before that; the check goes on in the background.
PATIENCE_SECONDS = 6.0
_MAX_REMEMBERED = 10_000
# How long clients that got part of a corrupt download may take to come back.
CORRUPT_SECONDS = 6 * 3600.0


class Archive:
    # A client that skips further ahead of a running download than this gets
    # its bytes from the Hub instead of waiting.
    MAX_WAIT_BYTES = 32 * 1024 * 1024

    def __init__(
        self,
        store: ArchiveStore,
        hub: HubClient,
        *,
        token: str = "",
        revalidate_seconds: float = 60.0,
        min_free_bytes: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.hub = hub
        self._own_token = token or None
        self._revalidate = revalidate_seconds
        self.min_free_bytes = min_free_bytes
        self._clock = clock
        self._downloads: dict[str, Download] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        # (repo, ref, token) -> (expires, commit)
        self._resolved: dict[tuple[str, str, str | None], tuple[float, str]] = {}
        # (repo, token) -> (expires, the Hub's refusal, if any)
        self._access: dict[tuple[str, str | None], tuple[float, HubError | None]] = {}
        # (repo, commit, path, token) -> expires, for files the Hub would send
        self._readable: dict[tuple[str, str, str, str | None], float] = {}
        self._corrupt: dict[str, float] = {}  # oid -> expires
        self.deleting: set[str] = set()  # models no download may start for
        self.deletions: Counter[str] = Counter()  # of each model, so far
        self._running: dict[tuple[Any, ...], asyncio.Task[Any]] = {}

    async def start(self) -> None:
        await asyncio.to_thread(self.store.open)

    async def close(self) -> None:
        """Stop downloads (they resume when next asked for) and connections."""
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*list(self._tasks), return_exceptions=True)
        await self.hub.close()

    def forget_answers(self) -> None:
        """Ask the Hub again, after the archive's contents changed."""
        self._resolved.clear()

    def downloading(self, repo: str) -> bool:
        return any(p[0] == repo for d in self._downloads.values() for p in d.places)

    def token_for(self, client_token: str | None) -> str | None:
        """The client's own token, else the archive's."""
        return client_token or self._own_token

    # --- helpers ------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = spawn(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _once[T](
        self,
        key: tuple[Any, ...],
        work: Callable[[], Coroutine[Any, Any, T]],
        patience: float | None = None,
    ) -> T:
        """Run *work* once for everyone asking at the same time.

        It is not cancelled with the client that asked first, or when
        *patience* runs out (TimeoutError)."""

        async def settle() -> tuple[T | None, Exception | None]:
            # Returned, not raised: nobody may be left waiting for it.
            try:
                return await work(), None
            except Exception as exc:
                return None, exc

        task = self._running.get(key)
        if task is None:
            task = self._spawn(settle())
            self._running[key] = task
            task.add_done_callback(lambda _t: self._running.pop(key, None))
        async with asyncio.timeout(patience):
            result, error = await asyncio.shield(task)
        if error is not None:
            raise error
        return result  # type: ignore[no-any-return]

    @staticmethod
    def _remember[K, V](memo: dict[K, V], key: K, value: V) -> V:
        if len(memo) >= _MAX_REMEMBERED:
            memo.clear()
        memo[key] = value
        return value

    # --- which commit -------------------------------------------------------

    async def resolve(
        self, repo: str, revision: str, client_token: str | None
    ) -> Snapshot:
        """The commit *revision* means for this client. Raises HubError if the
        Hub refuses and nothing was archived."""
        validate_repo(repo)
        validate_ref(revision)
        token = self.token_for(client_token)
        if is_commit(revision):
            snap = await asyncio.to_thread(self.store.snapshot, repo, revision)
            return snap or await self._record(repo, revision, token)

        pinned = await asyncio.to_thread(self.store.pin, repo, revision)
        if pinned is not None:
            snap = await asyncio.to_thread(self.store.snapshot, repo, pinned)
            if snap is not None:
                return snap

        key = (repo, revision, token)
        known = self._resolved.get(key)
        if known is not None and known[0] > self._clock():
            snap = await asyncio.to_thread(self.store.snapshot, repo, known[1])
            if snap is not None:
                return snap

        history = await asyncio.to_thread(self.store.ref_history, repo, revision)
        try:
            snap = await self._once(
                ("ref", *key),
                lambda: self._ask_hub(repo, revision, token, history),
                PATIENCE_SECONDS if history else None,
            )
        except (HubError, TimeoutError) as exc:
            archived = await self._newest(repo, history)
            if archived is None:
                raise
            logger.info(
                "Serving archived %s@%s (%s): %s",
                repo,
                revision,
                archived.commit[:12],
                exc or "Hugging Face is slow to answer",
            )
            snap = archived
        self._remember(
            self._resolved, key, (self._clock() + self._revalidate, snap.commit)
        )
        return snap

    async def _ask_hub(
        self, repo: str, ref: str, token: str | None, history: list[str]
    ) -> Snapshot:
        info = await self.hub.info(repo, ref, token)
        commit = info["sha"]
        if not is_commit(commit):
            raise HubError(502, "Hugging Face sent an unreadable commit")
        snap = await asyncio.to_thread(self.store.snapshot, repo, commit)
        # Gating can change without a new commit, so go by what it says now.
        restricted = bool(info.get("gated") or info.get("private"))
        if snap is None:
            tree = await self.hub.tree(repo, commit, token)
            snap = await asyncio.to_thread(
                self.store.save_snapshot, repo, commit, info, tree
            )
        if restricted and history:
            # A model that was gated since it was archived: stay on the
            # commit whose files we have, not one this client can't read.
            refusal = await self._refusal(snap, token)
            archived = await self._newest(repo, history, with_files=True)
            if refusal is not None and archived is not None:
                return archived
        await asyncio.to_thread(self.store.record_ref, repo, ref, commit)
        return snap

    async def _record(self, repo: str, commit: str, token: str | None) -> Snapshot:
        async def fetch() -> Snapshot:
            info = await self.hub.info(repo, commit, token)
            tree = await self.hub.tree(repo, commit, token)
            return await asyncio.to_thread(
                self.store.save_snapshot, repo, commit, info, tree
            )

        return await self._once(("commit", repo, commit, token), fetch)

    async def _newest(
        self, repo: str, history: list[str], *, with_files: bool = False
    ) -> Snapshot | None:
        """The newest commit with archived files, else the newest recorded."""

        def find() -> Snapshot | None:
            snaps = [s for c in history if (s := self.store.snapshot(repo, c))]
            for snap in snaps:
                if self.store.has_files(repo, snap.commit):
                    return snap
            return snaps[0] if snaps and not with_files else None

        return await asyncio.to_thread(find)

    async def _refusal(self, snap: Snapshot, token: str | None) -> HubError | None:
        """Why the Hub would not let *token* download this model, if so."""
        if not snap.files:
            return None
        key = (snap.repo, token)
        known = self._access.get(key)
        if known is not None and known[0] > self._clock():
            return known[1]
        smallest = min(snap.files.values(), key=lambda e: (e.size, e.path))
        refusal: HubError | None = None
        try:
            await self.hub.check_readable(snap.repo, snap.commit, smallest.path, token)
        except HubError as exc:
            if not exc.refused_access:
                return None  # not an answer about access; don't remember it
            refusal = exc
        self._remember(self._access, key, (self._clock() + self._revalidate, refusal))
        return refusal

    async def refs(self, repo: str, client_token: str | None) -> dict[str, Any]:
        """Branches and tags; those only the archive still has are added."""
        validate_repo(repo)
        names = await asyncio.to_thread(self.store.refs, repo)
        token = self.token_for(client_token)
        try:
            data = await self._once(
                ("refs", repo, token),
                lambda: self.hub.refs(repo, token),
                PATIENCE_SECONDS if names else None,
            )
        except HubError, TimeoutError:
            if not names:
                raise
            data = {}
        out = {**data, "tags": list(data.get("tags") or [])}
        branches = {
            str(b.get("name")): dict(b)
            for b in data.get("branches") or []
            if isinstance(b, dict)
        }
        tags = {t.get("name") for t in out["tags"] if isinstance(t, dict)}
        # The commit a client should use can differ from the Hub's (see
        # _ask_hub), and clients go on to ask for files by commit.
        for name in {*names, *(("main",) if "main" in branches else ())}:
            if name in tags or is_commit(name) or name.startswith("refs/"):
                continue
            try:
                snap = await self.resolve(repo, name, client_token)
            except HubError, TimeoutError:
                continue
            branches[name] = {
                "name": name,
                "ref": f"refs/heads/{name}",
                "targetCommit": snap.commit,
            }
        return {**out, "branches": list(branches.values())}

    # --- files --------------------------------------------------------------

    async def archived(self, snap: Snapshot, entry: Entry) -> bool:
        """Whether the file is in the archive. Lists it under this commit too:
        it may have arrived with another one."""

        return await asyncio.to_thread(self.store.link, snap.repo, snap.commit, entry)

    async def fallback(
        self, repo: str, revision: str, path: str
    ) -> tuple[Snapshot, Entry] | None:
        """The newest archived copy of *path* on a branch, for when the Hub
        won't give the current one."""
        if is_commit(revision):
            return None  # an exact version was asked for

        def find() -> tuple[Snapshot, Entry] | None:
            if self.store.pin(repo, revision) is not None:
                return None  # and so is this version
            for commit in self.store.ref_history(repo, revision):
                snap = self.store.snapshot(repo, commit)
                entry = snap.files.get(path) if snap else None
                if snap and entry and self.store.has_blob(entry):
                    return snap, entry
            return None

        return await asyncio.to_thread(find)

    async def check_access(self, snap: Snapshot, client_token: str | None) -> None:
        """Raise the Hub's refusal for a file that is not archived. Always asked:
        a model can be gated after its commit was recorded."""
        refusal = await self._refusal(snap, self.token_for(client_token))
        if refusal is not None:
            raise refusal

    async def check_file(
        self,
        snap: Snapshot,
        entry: Entry,
        client_token: str | None,
        *,
        patient: bool,
    ) -> None:
        """Raise what the Hub would answer a download of this file with.
        Unless *patient*, TimeoutError when it takes long."""
        token = self.token_for(client_token)
        key = (snap.repo, snap.commit, entry.path, token)
        if self._readable.get(key, 0) > self._clock():
            return
        async with asyncio.timeout(None if patient else PATIENCE_SECONDS):
            await self.hub.check_readable(snap.repo, snap.commit, entry.path, token)
        self._remember(self._readable, key, self._clock() + self._revalidate)

    def was_corrupt(self, entry: Entry) -> bool:
        """Whether a download of this file failed its hash lately. Clients that
        read along have wrong bytes and ask for the rest; they are sent the
        whole file instead, which makes them start over."""
        return self._corrupt.get(entry.oid, 0) > self._clock()

    async def has_room(self, entry: Entry) -> bool:
        """Whether the file fits, next to the downloads already running."""
        free = await asyncio.to_thread(self.store.free_bytes)
        # Counted after the wait: download() goes on to register its file
        # without another one, so files asked for together see each other.
        pending = sum(d.remaining for d in self._downloads.values())
        return free - pending - entry.size >= self.min_free_bytes

    async def download(
        self, snap: Snapshot, entry: Entry, client_token: str | None
    ) -> Download | None:
        """A running download of the file, or None if there is no room for it.
        Raises HubError if the Hub refuses."""
        deletions = self.deletions[snap.repo]

        def check_kept() -> None:
            """A deletion must not be followed by files of the old version."""
            if (
                snap.repo in self.deleting
                or self.deletions[snap.repo] != deletions
                or not recorded
            ):
                raise HubError(503, "This model was just deleted from the archive")

        recorded = await asyncio.to_thread(self.store.recorded, snap.repo, snap.commit)
        check_kept()
        token = self.token_for(client_token)
        while True:
            running = self._downloads.get(entry.oid)
            if running is None:
                break
            try:
                await running.wait_started()
            except Exception:
                # Refused to whoever started it, perhaps with another token.
                if self._downloads.get(entry.oid) is running:
                    self._downloads.pop(entry.oid)
                continue
            check_kept()
            running.places.append((snap.repo, snap.commit, entry))
            return running
        if not await self.has_room(entry):
            logger.warning(
                "Not archiving %s %s (%d bytes): too little free space",
                snap.repo,
                entry.path,
                entry.size,
            )
            return None
        check_kept()
        if entry.oid in self._downloads:  # started while we looked at the disk
            return await self.download(snap, entry, client_token)
        started = Download(self.store, self.hub, snap.repo, snap.commit, entry, token)
        self._downloads[entry.oid] = started

        async def run() -> None:
            try:
                await started.run()
            finally:
                if started.corrupt:
                    self._remember(
                        self._corrupt, entry.oid, self._clock() + CORRUPT_SECONDS
                    )
                if self._downloads.get(entry.oid) is started:
                    self._downloads.pop(entry.oid)

        self._spawn(run())
        try:
            await started.wait_started()
        except (DownloadError, OSError) as exc:
            raise HubError(502, f"The file could not be fetched: {exc}") from exc
        return started
