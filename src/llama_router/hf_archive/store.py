"""The archive on disk.

Plain files, readable without the router or its database::

    README.txt
    blobs/<oid>                        file contents, named by content hash
    incoming/<oid>.part                downloads in progress
    damaged/<oid>                      blobs that no longer match their hash
    checked.json                       when each blob last matched its hash
    exports.json                       files elsewhere that are links to blobs
    models/<owner>/<name>/
        refs/<ref>.json                which commits a branch or tag has meant,
                                       and the one it is pinned to
        status.json                    what the Hub last said about the model
        commits/<sha>/info.json        the Hub's model info
        commits/<sha>/tree.json        every file in the commit, with its hash
        commits/<sha>/files/<path>     links to the blobs that were archived

An *oid* is the hash the Hub itself uses as a file's ETag: the sha256 of a
large (LFS) file, or the git blob sha1 of a small one. Both can be checked
against the contents at any time.

Nothing here expires. Archived files are deleted only by
:meth:`ArchiveStore.remove`, when an administrator asks. One that no longer
matches its hash is moved to ``damaged/``, never deleted.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

logger = logging.getLogger(__name__)

_SEGMENT = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,95})")
_SHA = re.compile(r"[0-9a-f]{40}")
_OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Owner directory of the few old models that have no owner, such as "gpt2".
_NO_OWNER = "_"

_README = """\
This is a llama-router Hugging Face archive.

models/<owner>/<name>/commits/<commit>/files/ holds the archived files of one
version of a model, as links into blobs/. Copy them with a tool that follows
links (cp -L, rsync -L). A model without an owner is under models/_/.

A blob is named by its content hash: 64 characters are the file's sha256, 40
are its git blob sha1 ("git hash-object <file>").

Nothing in here is deleted automatically.
"""


class NotArchivedError(LookupError):
    """Something asked for by name that the archive does not have."""


class InvalidNameError(ValueError):
    """A repository, revision or path that cannot be stored safely."""


def is_commit(revision: str) -> bool:
    return _SHA.fullmatch(revision) is not None


def validate_repo(repo: str) -> str:
    parts = repo.split("/")
    safe = all(_SEGMENT.fullmatch(p) and ".." not in p for p in parts)
    if len(parts) > 2 or parts[0] == _NO_OWNER or not safe:
        raise InvalidNameError("invalid repository name")
    return repo


def validate_ref(ref: str) -> str:
    if not ref or len(ref) > 200 or not ref.isprintable():
        raise InvalidNameError("invalid revision")
    return ref


def valid_path(path: str) -> bool:
    return (
        bool(path)
        and "\0" not in path
        and "\\" not in path
        and all(p not in ("", ".", "..") for p in path.split("/"))
    )


@dataclass(frozen=True)
class Entry:
    """One file of a commit."""

    path: str
    oid: str
    size: int

    @property
    def etag(self) -> str:
        return f'"{self.oid}"'


@dataclass(frozen=True)
class Snapshot:
    """What the Hub said a commit contains."""

    repo: str
    commit: str
    info: dict[str, Any]
    files: dict[str, Entry]

    @property
    def restricted(self) -> bool:
        """Whether the Hub limited who could read it when it was recorded."""
        return bool(self.info.get("gated") or self.info.get("private"))


def entries_from_tree(tree: Iterable[dict[str, Any]]) -> dict[str, Entry]:
    """The files in a Hub tree listing; names that are not safe are left out."""
    files: dict[str, Entry] = {}
    for item in tree:
        path, lfs = item.get("path"), item.get("lfs") or {}
        oid = lfs.get("oid") or item.get("oid")
        size = lfs.get("size", item.get("size"))
        if (
            item.get("type") == "file"
            and isinstance(path, str)
            and valid_path(path)
            and isinstance(oid, str)
            and _OID.fullmatch(oid)
            and isinstance(size, int)
            and size >= 0
        ):
            files[path] = Entry(path, oid, size)
    return files


def hasher_for(entry_oid: str, size: int) -> Any:
    """A hash object that ends up at *entry_oid* if the contents are right."""
    if len(entry_oid) == 64:
        return hashlib.sha256()
    # Git's object name, not a security boundary we chose.
    return hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)


class ArchiveStore:
    """Blocking file operations; call them from a worker thread."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(os.path.normpath(Path(root).absolute()))
        self._snapshots: dict[tuple[str, str], Snapshot] = {}
        # Held while links and blobs are matched up, so a blob is not deleted
        # as unused while it is being linked.
        self._links = threading.RLock()

    def open(self) -> None:
        for name in ("blobs", "incoming", "models", "damaged"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        readme = self.root / "README.txt"
        if not readme.exists():
            readme.write_text(_README)

    # --- paths --------------------------------------------------------------

    def _under(self, *parts: str) -> Path:
        base = str(self.root)
        candidate = os.path.normpath(os.path.join(base, *parts))  # noqa: PTH118
        if not candidate.startswith(base + os.sep):
            raise InvalidNameError("path escapes the archive")
        return Path(candidate)

    def repo_dir(self, repo: str) -> Path:
        validate_repo(repo)
        owner, _, name = repo.rpartition("/")
        return self._under("models", owner or _NO_OWNER, name)

    def _commit_dir(self, repo: str, commit: str) -> Path:
        if not is_commit(commit):
            raise InvalidNameError("invalid commit")
        return self._under(str(self.repo_dir(repo)), "commits", commit)

    def _ref_path(self, repo: str, ref: str) -> Path:
        name = quote(validate_ref(ref), safe="").replace(".", "%2E")
        return self._under(str(self.repo_dir(repo)), "refs", f"{name}.json")

    def file_path(self, repo: str, commit: str, path: str) -> Path:
        if not valid_path(path):
            raise InvalidNameError("invalid file path")
        return self._under(str(self._commit_dir(repo, commit)), "files", path)

    def blob_path(self, oid: str) -> Path:
        if not _OID.fullmatch(oid):
            raise InvalidNameError("invalid content hash")
        return self._under("blobs", oid)

    def part_path(self, oid: str) -> Path:
        if not _OID.fullmatch(oid):
            raise InvalidNameError("invalid content hash")
        return self._under("incoming", f"{oid}.part")

    # --- JSON ---------------------------------------------------------------

    @staticmethod
    def _read_json(path: Path) -> Any:
        try:
            return json.loads(path.read_text())
        except FileNotFoundError, NotADirectoryError, ValueError:
            return None

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        """Replace *path* in one step, so a crash cannot leave half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(value, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            Path(tmp).chmod(0o644)
            Path(tmp).replace(path)
        except BaseException:
            with contextlib.suppress(OSError):
                Path(tmp).unlink()
            raise

    # --- commits ------------------------------------------------------------

    def snapshot(self, repo: str, commit: str) -> Snapshot | None:
        cached = self._snapshots.get((repo, commit))
        if cached is not None:
            return cached
        folder = self._commit_dir(repo, commit)
        with self._links:  # not while it is being deleted
            info = self._read_json(folder / "info.json")
            tree = self._read_json(folder / "tree.json")
            if not isinstance(info, dict) or not isinstance(tree, list):
                return None
            return self._remember(Snapshot(repo, commit, info, entries_from_tree(tree)))

    def raw_tree(self, repo: str, commit: str) -> list[dict[str, Any]]:
        """A recorded commit's file list as the Hub sent it."""
        tree = self._read_json(self._commit_dir(repo, commit) / "tree.json")
        return [i for i in tree if isinstance(i, dict)] if tree else []

    def save_snapshot(
        self, repo: str, commit: str, info: dict[str, Any], tree: list[dict[str, Any]]
    ) -> Snapshot:
        folder = self._commit_dir(repo, commit)
        with self._links:
            self._write_json(folder / "tree.json", tree)
            # Last: a commit counts as recorded once both files are there.
            self._write_json(folder / "info.json", info)
            return self._remember(Snapshot(repo, commit, info, entries_from_tree(tree)))

    def _remember(self, snap: Snapshot) -> Snapshot:
        if len(self._snapshots) >= 256:
            self._snapshots.pop(next(iter(self._snapshots)), None)
        self._snapshots[snap.repo, snap.commit] = snap
        return snap

    # --- refs ---------------------------------------------------------------

    def ref_history(self, repo: str, ref: str) -> list[str]:
        """The commits *ref* has pointed at, newest first."""
        return [commit for commit, _ in self.ref_visits(repo, ref)]

    def ref_visits(self, repo: str, ref: str) -> list[tuple[str, int]]:
        """The same, with when each was first seen there."""
        data = self._read_json(self._ref_path(repo, ref))
        if not isinstance(data, dict):
            return []
        return [
            (h["commit"], int(h.get("seen_at") or 0))
            for h in reversed(data.get("history") or [])
            if isinstance(h, dict) and is_commit(str(h.get("commit")))
        ]

    def record_ref(self, repo: str, ref: str, commit: str) -> None:
        """Note that *ref* now means *commit*; earlier commits stay listed."""
        path = self._ref_path(repo, ref)
        with self._links:
            if not self.recorded(repo, commit):
                return  # deleted meanwhile
            data = self._read_json(path)
            if not isinstance(data, dict):
                data = {"ref": ref, "history": []}
            history = [h for h in data.get("history") or [] if isinstance(h, dict)]
            if history and history[-1].get("commit") == commit:
                return
            history = [h for h in history if h.get("commit") != commit]
            history.append({"commit": commit, "seen_at": int(time.time())})
            self._write_json(path, {**data, "ref": ref, "history": history})

    def pin(self, repo: str, ref: str) -> str | None:
        """The commit *ref* was fixed to, whatever the Hub says."""
        data = self._read_json(self._ref_path(repo, ref))
        pinned = data.get("pinned") if isinstance(data, dict) else None
        return pinned if isinstance(pinned, str) and is_commit(pinned) else None

    def set_pin(self, repo: str, ref: str, commit: str | None) -> None:
        path = self._ref_path(repo, ref)
        with self._links:
            data = self._read_json(path)
            if not isinstance(data, dict):
                raise NotArchivedError("that branch is not archived")
            if commit is not None and self.snapshot(repo, commit) is None:
                raise NotArchivedError("that version is not archived")
            self._write_json(path, {**data, "pinned": commit})

    def refs(self, repo: str) -> list[str]:
        folder = self.repo_dir(repo) / "refs"
        if not folder.is_dir():
            return []
        return sorted(unquote(p.stem) for p in folder.glob("[!.]*.json"))

    # --- blobs --------------------------------------------------------------

    def has_blob(self, entry: Entry) -> bool:
        try:
            return self.blob_path(entry.oid).stat().st_size == entry.size
        except FileNotFoundError:
            return False

    def link(self, repo: str, commit: str, entry: Entry) -> bool:
        """Show an archived blob under its commit's files. False if the blob is
        not in the archive."""
        path = self.file_path(repo, commit, entry.path)
        with self._links:
            if not self.has_blob(entry) or not self.recorded(repo, commit):
                return False
            if not path.is_symlink():
                path.parent.mkdir(parents=True, exist_ok=True)
                target = os.path.relpath(self.blob_path(entry.oid), path.parent)
                with contextlib.suppress(FileExistsError):
                    path.symlink_to(target)
            return True

    def has_files(self, repo: str, commit: str) -> bool:
        """Whether any file of the commit was archived."""
        folder = self._commit_dir(repo, commit) / "files"
        return folder.is_dir() and any(folder.iterdir())

    def read_blob(self, entry: Entry) -> Iterator[bytes]:
        with self.blob_path(entry.oid).open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                yield chunk

    def commit_part(self, oid: str) -> None:
        """Turn a verified download into a blob."""
        part = self.part_path(oid)
        with part.open("rb") as fh:
            os.fsync(fh.fileno())
        part.chmod(0o644)
        with self._links:
            part.replace(self.blob_path(oid))
        self._repair_exports(oid)

    def discard_part(self, oid: str) -> None:
        self.part_path(oid).unlink(missing_ok=True)

    def free_bytes(self) -> int:
        return shutil.disk_usage(self.root).free

    def export(self, entry: Entry, path: Path) -> None:
        """Put an archived file at *path*, outside the archive: as a hard link,
        which takes no more disk space, or else as a copy."""
        blob = self.blob_path(entry.oid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            if path.samefile(blob):
                return
        self._note_export(entry.oid, path)
        # A name of its own: two pulls of one model can get here together.
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            try:
                tmp.hardlink_to(blob)
            except OSError:  # another disk, or a file system without links
                shutil.copyfile(blob, tmp)
            tmp.replace(path)
        finally:
            # replace() does nothing when both are links to one file.
            tmp.unlink(missing_ok=True)

    def _note_export(self, oid: str, path: Path) -> None:
        with self._links:
            exports = self._read_json(self.root / "exports.json") or {}
            places = exports.setdefault(oid, [])
            if str(path.absolute()) not in places:
                places.append(str(path.absolute()))
                self._write_json(self.root / "exports.json", exports)

    def retry_repairs(self) -> None:
        """Repair what could not be when the good copy arrived, such as files
        on a disk that was not mounted."""
        folder = self.root / "damaged"
        for damaged in list(folder.iterdir()) if folder.is_dir() else []:
            if _OID.fullmatch(damaged.name) and self.blob_path(damaged.name).exists():
                self._repair_exports(damaged.name)

    def _repair_exports(self, oid: str) -> None:
        """A blob found damaged is still what files linked to it hold. Give
        them the good copy that has just arrived."""
        damaged = self._under("damaged", oid)
        if not damaged.exists():
            return
        exports = self._read_json(self.root / "exports.json") or {}
        for place in exports.get(oid, []):
            path = Path(place)
            try:
                if path.samefile(damaged):
                    size = self.blob_path(oid).stat().st_size
                    self.export(Entry(path.name, oid, size), path)
                    logger.info("Replaced the damaged file %s", path)
            except FileNotFoundError:
                continue  # deleted since
            except OSError as exc:
                logger.error("The damaged file %s was not replaced: %s", path, exc)

    # --- what is here -------------------------------------------------------

    def repos(self) -> list[str]:
        """Every model with a recorded commit."""
        found = []
        for folder in (self.root / "models").glob("*/*/commits"):
            owner, name = folder.parent.parent.name, folder.parent.name
            repo = name if owner == _NO_OWNER else f"{owner}/{name}"
            with contextlib.suppress(InvalidNameError):
                found.append(validate_repo(repo))
        return sorted(found, key=str.lower)

    def recorded(self, repo: str, commit: str) -> bool:
        """Whether the version is on disk, not only remembered."""
        return (self._commit_dir(repo, commit) / "info.json").is_file()

    def commits(self, repo: str) -> list[str]:
        folder = self.repo_dir(repo) / "commits"
        if not folder.is_dir():
            return []
        return sorted(p.name for p in folder.iterdir() if is_commit(p.name))

    def archived_paths(self, snap: Snapshot) -> set[str]:
        """The commit's files that are here, whichever version brought them."""
        return {path for path, entry in snap.files.items() if self.has_blob(entry)}

    def status(self, repo: str) -> dict[str, Any]:
        data = self._read_json(self.repo_dir(repo) / "status.json")
        return data if isinstance(data, dict) else {}

    def set_status(self, repo: str, code: int, message: str) -> None:
        """Note what the Hub said: *code* 200, or why it refused. ``since`` is
        when it first said so."""
        folder = self.repo_dir(repo)
        if not folder.is_dir():
            return
        old = self.status(repo)
        now = int(time.time())
        since = old.get("since", now) if old.get("code") == code else now
        self._write_json(
            folder / "status.json",
            {"code": code, "message": message, "since": since, "checked_at": now},
        )

    # --- deleting -----------------------------------------------------------

    def remove(self, repo: str, commit: str | None = None) -> int:
        """Delete a model, or one of its versions, and the blobs that no other
        recorded version contains. Returns the bytes freed."""
        folder = self.repo_dir(repo)
        if commit is not None:
            folder = self._commit_dir(repo, commit)
        with self._links:
            if not folder.is_dir():
                raise NotArchivedError("that is not in the archive")
            if commit is not None:
                if any(self.pin(repo, r) == commit for r in self.refs(repo)):
                    raise ValueError("a branch is pinned to that version")
                self._forget_commit(repo, commit)
            mine = self._linked_blobs(folder)
            shutil.rmtree(folder)
            for key in [k for k in self._snapshots if k[0] == repo]:
                self._snapshots.pop(key, None)
            freed = 0
            for name in mine - self._needed_blobs():
                blob = self.blob_path(name)
                with contextlib.suppress(FileNotFoundError):
                    stat = blob.stat()
                    blob.unlink()
                    # Another link to it (see export) still holds the space.
                    freed += stat.st_size if stat.st_nlink == 1 else 0
            return freed

    def _forget_commit(self, repo: str, commit: str) -> None:
        for ref in self.refs(repo):
            path = self._ref_path(repo, ref)
            data = self._read_json(path) or {}
            history = [
                h for h in data.get("history") or [] if h.get("commit") != commit
            ]
            if history or data.get("pinned"):
                self._write_json(path, {**data, "history": history})
            else:
                path.unlink(missing_ok=True)

    def _needed_blobs(self) -> set[str]:
        """Every blob some version contains. Links alone do not tell: a file is
        linked under a version only once it is asked for there."""
        needed = self._linked_blobs(self.root / "models")
        for repo in self.repos():
            for commit in self.commits(repo):
                needed.update(
                    e.oid
                    for e in entries_from_tree(self.raw_tree(repo, commit)).values()
                )
        return needed

    @staticmethod
    def _linked_blobs(folder: Path) -> set[str]:
        """Names of the blobs that files under *folder* link to."""
        found = set()
        for parent, _folders, files in folder.walk():
            for name in files:
                path = parent / name
                if path.is_symlink():
                    found.add(path.readlink().name)
        return found

    # --- checking -----------------------------------------------------------

    def blobs_to_check(self, older_than: float) -> list[str]:
        """Blobs last checked before the time *older_than*, oldest first. A
        blob counts as checked when it was stored."""
        checked = self._read_json(self.root / "checked.json") or {}
        due = []
        for name, stat in self._blob_stats():
            last = checked.get(name) or stat.st_mtime
            if last < older_than:
                due.append((last, name))
        return [name for _, name in sorted(due)]

    def check_blob(self, oid: str) -> bool:
        """Whether a blob still matches its hash. If not, it is set aside, so
        it is fetched again when next asked for."""
        path = self.blob_path(oid)
        try:
            with path.open("rb") as fh:
                read = os.fstat(fh.fileno())
                hasher = hasher_for(oid, read.st_size)
                while chunk := fh.read(8 * 1024 * 1024):
                    hasher.update(chunk)
        except FileNotFoundError:
            return True  # deleted meanwhile
        if hasher.hexdigest() != oid:
            aside = self._under("damaged", oid)
            aside.parent.mkdir(exist_ok=True)
            with self._links, contextlib.suppress(FileNotFoundError):
                # Unless a new download has taken its place meanwhile.
                if path.stat().st_ino == read.st_ino:
                    path.replace(aside)
                    return False
            return True
        checked = self._read_json(self.root / "checked.json") or {}
        checked[oid] = int(time.time())
        self._write_json(self.root / "checked.json", checked)
        return True

    def damaged(self) -> int:
        folder = self.root / "damaged"
        return sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0

    def used_bytes(self) -> int:
        return sum(stat.st_size for _, stat in self._blob_stats())

    def _blob_stats(self) -> Iterator[tuple[str, os.stat_result]]:
        for blob in (self.root / "blobs").iterdir():
            # One may be deleted, or set aside as damaged, meanwhile.
            with contextlib.suppress(FileNotFoundError):
                if _OID.fullmatch(blob.name):
                    yield blob.name, blob.stat()
