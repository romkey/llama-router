"""The archive on disk.

Plain files, readable without the router or its database::

    README.txt
    blobs/<oid>                        file contents, named by content hash
    incoming/<oid>.part                downloads in progress
    models/<owner>/<name>/
        refs/<ref>.json                which commits a branch or tag has meant
        commits/<sha>/info.json        the Hub's model info
        commits/<sha>/tree.json        every file in the commit, with its hash
        commits/<sha>/files/<path>     links to the blobs that were archived

An *oid* is the hash the Hub itself uses as a file's ETag: the sha256 of a
large (LFS) file, or the git blob sha1 of a small one. Both can be checked
against the contents at any time.

Nothing here expires. Only :meth:`ArchiveStore.discard_part` deletes anything,
and only an unfinished or corrupt download.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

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

    def open(self) -> None:
        for name in ("blobs", "incoming", "models"):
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
        data = self._read_json(self._ref_path(repo, ref))
        if not isinstance(data, dict):
            return []
        return [
            h["commit"]
            for h in reversed(data.get("history") or [])
            if isinstance(h, dict) and is_commit(str(h.get("commit")))
        ]

    def record_ref(self, repo: str, ref: str, commit: str) -> None:
        """Note that *ref* now means *commit*; earlier commits stay listed."""
        path = self._ref_path(repo, ref)
        data = self._read_json(path)
        if not isinstance(data, dict):
            data = {"ref": ref, "history": []}
        history = [h for h in data.get("history") or [] if isinstance(h, dict)]
        if history and history[-1].get("commit") == commit:
            return
        history = [h for h in history if h.get("commit") != commit]
        history.append({"commit": commit, "seen_at": int(time.time())})
        self._write_json(path, {**data, "ref": ref, "history": history})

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

    def link(self, repo: str, commit: str, entry: Entry) -> None:
        """Show an archived blob under its commit's files."""
        path = self.file_path(repo, commit, entry.path)
        if path.is_symlink():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(self.blob_path(entry.oid), path.parent)
        with contextlib.suppress(FileExistsError):
            path.symlink_to(target)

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
        part.replace(self.blob_path(oid))

    def discard_part(self, oid: str) -> None:
        self.part_path(oid).unlink(missing_ok=True)

    def free_bytes(self) -> int:
        return shutil.disk_usage(self.root).free
