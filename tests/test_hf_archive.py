"""The Hugging Face archive: an HF_ENDPOINT that never forgets a model."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from urllib.parse import unquote

import httpx
import pytest

from llama_router.background import drain
from llama_router.hf_archive import archive as archive_mod
from llama_router.hf_archive import download as download_mod
from llama_router.hf_archive.app import create_app, parse_range
from llama_router.hf_archive.archive import Archive
from llama_router.hf_archive.hub import LOOP_HEADER, HubClient, HubError
from llama_router.hf_archive.store import (
    ArchiveStore,
    InvalidNameError,
    entries_from_tree,
    valid_path,
    validate_repo,
)

HUB = "https://hub.test"
CDN = "https://cdn.test"
REPO = "org/model"
C1, C2 = "1" * 40, "2" * 40


def git_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Body(httpx.AsyncByteStream):
    """A response body in small pieces; *cut* breaks the connection early."""

    def __init__(
        self, data: bytes, cut: int | None = None, gate: asyncio.Event | None = None
    ) -> None:
        self.data, self.cut, self.gate = data, cut, gate

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i in range(0, len(self.data), 100):
            if self.cut is not None and i >= self.cut:
                raise httpx.ReadError("connection lost")
            if self.gate is not None and i >= 1000:
                await self.gate.wait()
            yield self.data[i : i + 100]


@dataclass
class FakeHub:
    """Enough of the Hub: LFS files redirect to a CDN, small ones do not."""

    commits: dict[str, dict[str, bytes]] = field(default_factory=dict)
    refs: dict[str, str] = field(default_factory=dict)
    gated: bool = False
    good_token: str = "hf_good"  # noqa: S105
    status: int | None = None  # answer everything with this
    down: bool = False
    requests: list[httpx.Request] = field(default_factory=list)
    cuts: list[int] = field(default_factory=list)
    corrupt: bool = False
    ignore_range: bool = False
    gate: asyncio.Event | None = None
    page_size: int = 1000

    def tree(self, commit: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        folders: set[str] = set()
        for path, data in self.commits[commit].items():
            if "/" in path and (d := path.rpartition("/")[0]) not in folders:
                folders.add(d)
                items.append({"type": "directory", "oid": "d" * 40, "path": d})
            item = {"type": "file", "path": path, "size": len(data)}
            if path.endswith(".gguf"):
                item |= {
                    "oid": "f" * 40,
                    "lfs": {"oid": sha256(data), "size": len(data)},
                    "xetHash": "abc",
                }
            else:
                item["oid"] = git_oid(data)
            items.append(item)
        return items

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("no route", request=request)
        if request.url.host == "cdn.test":
            assert "authorization" not in request.headers
            return self._file(request, request.url.path.strip("/"))
        if self.status is not None:
            code = {401: "RepoNotFound", 404: "RepoNotFound"}.get(self.status, "")
            return httpx.Response(
                self.status, headers={"X-Error-Code": code, "X-Error-Message": "gone"}
            )
        parts = [
            unquote(p) for p in request.url.raw_path.decode().split("?")[0].split("/")
        ]
        if parts[1:3] == ["api", "models"]:
            return self._api(request, parts[5:])
        if parts[1] == "datasets":
            return self._dataset(request)
        if parts[1:4] == ["org", "model", "resolve"]:
            return self._resolve(request, parts[4], "/".join(parts[5:]))
        return httpx.Response(404, headers={"X-Error-Code": "RepoNotFound"})

    def _commit(self, revision: str) -> str | None:
        return self.refs.get(revision, revision if revision in self.commits else None)

    def _api(self, request: httpx.Request, rest: list[str]) -> httpx.Response:
        if rest == ["refs"]:
            return httpx.Response(
                200,
                json={
                    "tags": [],
                    "branches": [
                        {"name": n, "ref": f"refs/heads/{n}", "targetCommit": c}
                        for n, c in self.refs.items()
                    ],
                },
            )
        commit = self._commit(rest[1]) if len(rest) > 1 else None
        if commit is None:
            return httpx.Response(404, headers={"X-Error-Code": "RevisionNotFound"})
        if rest[0] == "revision":
            files = [{"rfilename": p} for p in self.commits[commit]]
            return httpx.Response(
                200,
                json={
                    "id": REPO,
                    "sha": commit,
                    "gated": "auto" if self.gated else False,
                    "siblings": files,
                },
            )
        items = self.tree(commit)
        start = int(request.url.params.get("cursor", "0"))
        page = items[start : start + self.page_size]
        headers = {}
        if start + self.page_size < len(items):
            following = request.url.copy_set_param("cursor", start + self.page_size)
            headers["Link"] = f'<{following}>; rel="next"'
        return httpx.Response(200, json=page, headers=headers)

    def _resolve(
        self, request: httpx.Request, revision: str, path: str
    ) -> httpx.Response:
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if self.gated and token != self.good_token:
            return httpx.Response(
                401, headers={"X-Error-Code": "GatedRepo", "X-Error-Message": "no"}
            )
        commit = self._commit(revision)
        if commit is None or path not in self.commits[commit]:
            return httpx.Response(404, headers={"X-Error-Code": "EntryNotFound"})
        if path.endswith(".gguf"):
            return httpx.Response(
                302, headers={"Location": f"{CDN}/{commit}/{path}", "X-Xet-Hash": "abc"}
            )
        return self._file(request, f"{commit}/{path}")

    def _file(self, request: httpx.Request, name: str) -> httpx.Response:
        commit, _, path = name.partition("/")
        data = self.commits[commit][path]
        if self.corrupt:
            data = bytes(len(data))
        status, wanted = 200, request.headers.get("range")
        if wanted and not self.ignore_range:
            start, _, end = wanted.removeprefix("bytes=").partition("-")
            data = data[int(start) : int(end) + 1 if end else None]
            status = 206
        # Small files are not cut, nor are checks of whether one can be read.
        cut = self.cuts.pop(0) if self.cuts and path.endswith(".gguf") else None
        return httpx.Response(status, stream=Body(data, cut, self.gate))

    def _dataset(self, request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(
                302,
                headers={
                    "Location": f"{CDN}/x",
                    "X-Linked-Size": "7",
                    "X-Linked-ETag": '"e"',
                    "X-Repo-Commit": C1,
                    "X-Xet-Hash": "abc",
                },
            )
        if request.url.path.endswith(".json"):
            kind = {"Content-Type": "application/json"}
            return httpx.Response(200, content=DATASET_JSON, headers=kind)
        return httpx.Response(200, content=b"dataset")

    def downloads(self) -> int:
        return sum(
            1 for r in self.requests if r.method == "GET" and "/resolve/" in r.url.path
        )


DATASET_JSON = b'{"a":  1.0,\n "xetHash": "mine"}\n'
BIG = bytes(range(256)) * 40  # 10240 bytes
CONFIG = b'{"a": 1}'


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Rig:
    hub: FakeHub
    archive: Archive
    http: httpx.AsyncClient
    root: Path
    clock: Clock

    async def get(self, path: str, **kw: Any) -> httpx.Response:
        return await self.http.get(path, **kw)

    def later(self) -> None:
        """Past the time an answer from the Hub is relied on."""
        self.clock.now += 1000

    async def reopen(self) -> Archive:
        """What a restart would find on disk."""
        return Archive(ArchiveStore(self.root), self.archive.hub, clock=self.clock)


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub(
        commits={C1: {"config.json": CONFIG, "q/big.gguf": BIG}}, refs={"main": C1}
    )


@pytest.fixture
async def rig(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Rig]:
    monkeypatch.setattr(download_mod, "RETRY_SECONDS", 0)
    monkeypatch.setattr(download_mod, "FLUSH_BYTES", 256)
    clock = Clock()
    client = HubClient(HUB, transport=httpx.MockTransport(hub))
    archive = Archive(ArchiveStore(tmp_path / "a"), client, clock=clock)
    await archive.start()
    app = create_app(archive)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://archive.test",
        follow_redirects=True,
    ) as http:
        yield Rig(hub, archive, http, tmp_path / "a", clock)
    await archive.close()


BIG_URL = f"/{REPO}/resolve/main/q/big.gguf"
CONFIG_URL = f"/{REPO}/resolve/main/config.json"


# --- downloads --------------------------------------------------------------------


async def test_file_is_streamed_stored_and_served_again(rig: Rig) -> None:
    first = await rig.get(BIG_URL)
    assert first.status_code == 200
    assert first.content == BIG
    assert first.headers["etag"] == f'"{sha256(BIG)}"'
    assert first.headers["x-repo-commit"] == C1
    assert "x-xet-hash" not in first.headers
    await drain()
    assert (await rig.get(BIG_URL)).content == BIG
    assert rig.hub.downloads() == 1
    # Usable without the router.
    link = rig.root / "models/org/model/commits" / C1 / "files/q/big.gguf"
    assert link.is_symlink()
    assert not link.readlink().is_absolute()
    assert link.read_bytes() == BIG


async def test_head_has_what_huggingface_hub_reads(rig: Rig) -> None:
    resp = await rig.http.head(BIG_URL)
    assert resp.status_code == 200
    assert resp.headers["content-length"] == str(len(BIG))
    assert resp.headers["x-linked-size"] == str(len(BIG))
    assert resp.headers["x-linked-etag"] == f'"{sha256(BIG)}"'
    assert rig.hub.downloads() == 0
    await rig.get(BIG_URL)
    await drain()
    again = await rig.http.head(BIG_URL)
    assert dict(again.headers) == dict(resp.headers)


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize(
    ("header", "status", "expected"),
    [
        ("bytes=100-199", 206, BIG[100:200]),
        ("bytes=10000-", 206, BIG[10000:]),
        ("bytes=-5", 206, BIG[-5:]),
        ("bytes=99999-", 416, None),
        ("lines=1-2", 200, BIG),
    ],
)
async def test_ranges(
    rig: Rig, stored: bool, header: str, status: int, expected: bytes | None
) -> None:
    if stored:
        await rig.get(BIG_URL)
        await drain()
    if stored and header.startswith("lines"):
        pytest.skip("Starlette refuses other units for a stored file")
    resp = await rig.get(BIG_URL, headers={"Range": header})
    assert resp.status_code == status
    if expected is not None:
        assert resp.content == expected


async def test_one_download_for_clients_asking_together(rig: Rig) -> None:
    replies = await asyncio.gather(*(rig.get(BIG_URL) for _ in range(5)))
    assert all(r.content == BIG for r in replies)
    assert rig.hub.downloads() == 1


async def test_download_finishes_after_the_client_leaves(rig: Rig) -> None:
    rig.hub.gate = asyncio.Event()
    snap = await rig.archive.resolve(REPO, "main", None)
    entry = snap.files["q/big.gguf"]
    download = await rig.archive.download(snap, entry, None)
    assert download is not None
    reader = download.read(0, entry.size)
    assert await anext(reader)
    await reader.aclose()  # type: ignore[attr-defined]
    rig.hub.gate.set()
    await drain()
    assert await rig.archive.archived(snap, entry)


async def test_dropped_connection_is_resumed(rig: Rig) -> None:
    rig.hub.cuts = [3000, 2000]
    assert (await rig.get(BIG_URL)).content == BIG
    await drain()
    ranges = [
        r.headers.get("range") for r in rig.hub.requests if r.url.host == "cdn.test"
    ]
    assert ranges == [None, "bytes=3000-", "bytes=5000-"]


async def test_unfinished_download_continues_after_a_restart(rig: Rig) -> None:
    (rig.root / "incoming" / f"{sha256(BIG)}.part").write_bytes(BIG[:4000])
    assert (await rig.get(BIG_URL)).content == BIG
    assert rig.hub.requests[-1].headers["range"] == "bytes=4000-"


async def test_ignored_range_starts_over(rig: Rig) -> None:
    rig.hub.ignore_range = True
    (rig.root / "incoming" / f"{sha256(BIG)}.part").write_bytes(b"x" * 4000)
    await rig.get(CONFIG_URL)
    snap = await rig.archive.resolve(REPO, "main", None)
    download = await rig.archive.download(snap, snap.files["q/big.gguf"], None)
    assert download is not None
    await drain()
    assert (await rig.get(BIG_URL)).content == BIG


async def test_corrupt_file_is_never_stored_or_completed(rig: Rig) -> None:
    rig.hub.corrupt = True
    with pytest.raises(download_mod.DownloadError):
        await rig.get(BIG_URL)
    await drain()
    assert list((rig.root / "blobs").iterdir()) == []
    assert list((rig.root / "incoming").iterdir()) == []
    rig.hub.corrupt = False
    assert (await rig.get(BIG_URL)).content == BIG


async def test_gives_up_after_repeated_failures(rig: Rig) -> None:
    rig.hub.cuts = [0] * 20
    with pytest.raises(download_mod.DownloadError):
        await rig.get(BIG_URL)
    await drain()
    assert rig.hub.downloads() == download_mod.ATTEMPTS


async def test_failure_before_the_first_byte_is_an_error_reply(rig: Rig) -> None:
    await rig.get(CONFIG_URL)
    rig.hub.status = 500
    resp = await rig.get(BIG_URL)
    assert resp.status_code == 502
    assert "x-error-message" in resp.headers


async def test_head_leads_to_the_exact_version(rig: Rig) -> None:
    resp = await rig.http.head(BIG_URL, follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == f"/{REPO}/resolve/{C1}/q/big.gguf"
    assert resp.headers["x-repo-commit"] == C1
    exact = await rig.http.head(resp.headers["location"], follow_redirects=False)
    assert exact.status_code == 200


@pytest.mark.parametrize("trouble", ["removed", "down", "slow"])
async def test_head_never_promises_a_file_that_get_would_not_send(
    rig: Rig, trouble: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new version's weights were never archived, the old one's were, and
    they are the same size, so a client could not tell them apart."""
    await rig.get(BIG_URL)
    await drain()
    rig.hub.commits[C2] = {"config.json": b"new", "q/big.gguf": BIG[::-1]}
    rig.hub.refs["main"] = C2
    rig.later()
    await rig.get(CONFIG_URL)
    if trouble == "removed":
        rig.hub.status = 404
    elif trouble == "down":
        rig.hub.down = True
    else:
        monkeypatch.setattr(archive_mod, "PATIENCE_SECONDS", 0.05)

        async def never(*_args: Any) -> None:
            await asyncio.sleep(60)

        monkeypatch.setattr(rig.archive.hub, "check_readable", never)
    head = await rig.http.head(BIG_URL)
    assert head.headers["x-repo-commit"] == C1
    assert head.headers["x-linked-etag"] == f'"{sha256(BIG)}"'
    assert (await rig.get(str(head.url))).content == BIG


async def test_rest_of_a_file_never_comes_from_another_version(rig: Rig) -> None:
    await rig.get(BIG_URL)
    await drain()
    rig.hub.commits[C2] = {"config.json": b"new", "q/big.gguf": BIG[::-1]}
    rig.hub.refs["main"] = C2
    rig.later()
    await rig.get(CONFIG_URL)
    rig.hub.down = True
    resp = await rig.get(BIG_URL, headers={"Range": "bytes=5000-"})
    assert resp.status_code == 502


async def test_client_with_part_of_a_corrupt_file_is_sent_all_of_it(rig: Rig) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    rig.hub.corrupt = True
    snap = await rig.archive.resolve(REPO, "main", None)
    download = await rig.archive.download(snap, snap.files["q/big.gguf"], None)
    assert download is not None
    await drain()
    assert download.error is not None
    rig.hub.corrupt = False
    rest = {"Range": "bytes=5000-"}
    for _ in range(2):  # while it downloads again, and from the archive
        resp = await rig.get(BIG_URL, headers=rest)
        assert (resp.status_code, resp.content) == (200, BIG)
        await drain()
    rig.clock.now += archive_mod.CORRUPT_SECONDS
    assert (await rig.get(BIG_URL, headers=rest)).status_code == 206


async def test_leftover_that_is_whole_but_wrong_is_fetched_again(rig: Rig) -> None:
    part = rig.root / "incoming" / f"{sha256(BIG)}.part"
    part.write_bytes(bytes(len(BIG)))
    assert (await rig.get(BIG_URL)).content == BIG
    await drain()
    part.write_bytes(BIG)
    (rig.root / "blobs" / part.stem).unlink()
    before = rig.hub.downloads()
    assert (await rig.get(BIG_URL)).content == BIG
    assert rig.hub.downloads() == before


async def test_file_is_listed_in_every_version_that_waited_for_it(rig: Rig) -> None:
    rig.hub.commits[C2] = {"q/big.gguf": BIG}
    gate = rig.hub.gate = asyncio.Event()
    replies = [
        asyncio.create_task(rig.get(f"/{REPO}/resolve/{c}/q/big.gguf"))
        for c in (C1, C2)
    ]
    while len([p for d in rig.archive._downloads.values() for p in d.places]) < 2:
        await asyncio.sleep(0)
    gate.set()
    await asyncio.gather(*replies)
    await drain()
    for commit in (C1, C2):
        link = rig.root / "models" / REPO / "commits" / commit / "files/q/big.gguf"
        assert link.read_bytes() == BIG


async def test_error_text_from_the_hub_is_made_fit_for_a_header(rig: Rig) -> None:
    error = HubError(403, "ask “nicely”\n", {"X-Error-Message": "“ask”\n"})
    rig.archive.hub.info = AsyncMock(side_effect=error)  # type: ignore[method-assign]
    resp = await rig.get(CONFIG_URL)
    assert (resp.status_code, resp.headers["x-error-message"]) == (403, "?ask?")


async def test_empty_file(rig: Rig) -> None:
    rig.hub.commits[C1]["empty.txt"] = b""
    for _ in range(2):
        resp = await rig.get(f"/{REPO}/resolve/main/empty.txt")
        assert resp.status_code == 200
        assert resp.content == b""
        await drain()
    assert rig.hub.downloads() == 1


async def test_full_disk_passes_files_on_without_storing(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rig.archive.store, "free_bytes", lambda: len(BIG) - 1)
    assert (await rig.get(BIG_URL)).content == BIG
    part = await rig.get(BIG_URL, headers={"Range": "bytes=5-9"})
    assert part.content == BIG[5:10]
    assert list((rig.root / "blobs").iterdir()) == []


async def test_files_asked_for_together_do_not_overfill_the_disk(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = BIG[::-1]
    rig.hub.commits[C1]["other.gguf"] = other
    monkeypatch.setattr(rig.archive.store, "free_bytes", lambda: len(BIG) + 100)
    gate = rig.hub.gate = asyncio.Event()
    snap = await rig.archive.resolve(REPO, "main", None)
    started = await asyncio.gather(
        *(
            rig.archive.download(snap, snap.files[p], None)
            for p in ("q/big.gguf", "other.gguf")
        )
    )
    assert started.count(None) == 1
    gate.set()


async def test_client_far_ahead_of_the_download_is_not_kept_waiting(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Archive, "MAX_WAIT_BYTES", 100)
    gate = rig.hub.gate = asyncio.Event()
    snap = await rig.archive.resolve(REPO, "main", None)
    await rig.archive.download(snap, snap.files["q/big.gguf"], None)
    rig.hub.gate = None
    resp = await rig.get(BIG_URL, headers={"Range": "bytes=10000-"})
    assert resp.content == BIG[10000:]
    gate.set()


# --- an archive, not a cache --------------------------------------------------------


@pytest.mark.parametrize("trouble", ["down", 401, 403, 404, 429, 500])
async def test_archived_model_outlives_the_hub(rig: Rig, trouble: str | int) -> None:
    await rig.get(BIG_URL)
    await rig.get(CONFIG_URL)
    await drain()
    if trouble == "down":
        rig.hub.down = True
    else:
        rig.hub.status = int(trouble)
    rig.later()
    assert (await rig.get(BIG_URL)).content == BIG
    info = await rig.get(f"/api/models/{REPO}/revision/main")
    assert info.json()["sha"] == C1
    tree = await rig.get(f"/api/models/{REPO}/tree/{C1}?recursive=true")
    assert {i["path"] for i in tree.json()} == {"config.json", "q", "q/big.gguf"}
    refs = await rig.get(f"/api/models/{REPO}/refs")
    assert refs.json()["branches"][0]["targetCommit"] == C1
    # After a restart too.
    fresh = await rig.reopen()
    assert (await fresh.resolve(REPO, "main", None)).commit == C1


async def test_model_gated_later_stays_available(rig: Rig) -> None:
    await rig.get(BIG_URL)
    await drain()
    # Gating usually comes with a new commit, whose files are refused.
    rig.hub.commits[C2] = {"config.json": b"new", "q/big.gguf": b"y" * 50}
    rig.hub.refs["main"] = C2
    rig.hub.gated = True
    rig.later()
    resp = await rig.get(BIG_URL)
    assert resp.content == BIG
    assert resp.headers["x-repo-commit"] == C1
    assert (await rig.get(f"/api/models/{REPO}")).json()["sha"] == C1
    # Someone the Hub lets in gets the new version.
    mine = {"Authorization": "Bearer hf_good"}
    assert (await rig.get(BIG_URL, headers=mine)).content == b"y" * 50


async def test_gating_without_a_new_commit_covers_files_not_archived(rig: Rig) -> None:
    await rig.get(CONFIG_URL)  # recorded while public
    rig.hub.gated = True
    rig.later()
    gate = rig.hub.gate = asyncio.Event()
    mine = {"Authorization": "Bearer hf_good"}
    allowed = asyncio.create_task(rig.get(BIG_URL, headers=mine))
    while not rig.archive._downloads:
        await asyncio.sleep(0)
    # Someone else's download is under way, but this client may not join it.
    async with asyncio.timeout(5):
        assert (await rig.get(BIG_URL)).status_code == 401
        by_commit = f"/{REPO}/resolve/{C1}/q/big.gguf"
        assert (await rig.get(by_commit)).status_code == 401
    gate.set()
    assert (await allowed).content == BIG


async def test_gated_file_archived_by_one_client_is_open_to_all(rig: Rig) -> None:
    rig.hub.gated = True
    refused = await rig.get(BIG_URL)
    assert refused.status_code == 401
    assert refused.headers["x-error-code"] == "GatedRepo"
    head = await rig.http.head(BIG_URL)
    assert head.status_code == 401
    mine = {"Authorization": "Bearer hf_good"}
    assert (await rig.get(BIG_URL, headers=mine)).content == BIG
    await drain()
    assert (await rig.get(BIG_URL)).content == BIG
    # Not the files nobody fetched.
    assert (await rig.get(CONFIG_URL)).status_code == 401


async def test_the_archives_token_is_used_for_clients_without_one(
    rig: Rig, tmp_path: Path
) -> None:
    rig.hub.gated = True
    rig.archive._own_token = "hf_good"  # noqa: S105
    assert (await rig.get(BIG_URL)).content == BIG
    wrong = await rig.get(CONFIG_URL, headers={"Authorization": "Bearer hf_bad"})
    assert wrong.status_code == 401


async def test_new_commit_is_followed_and_old_one_kept(rig: Rig) -> None:
    await rig.get(BIG_URL)
    await drain()
    rig.hub.commits[C2] = {"config.json": b"v2", "q/big.gguf": BIG}
    rig.hub.refs["main"] = C2
    assert (await rig.get(CONFIG_URL)).headers["x-repo-commit"] == C1  # recent answer
    rig.later()
    resp = await rig.get(CONFIG_URL)
    assert resp.content == b"v2"
    before = rig.hub.downloads()
    # The same contents under another commit are not fetched again.
    assert (await rig.get(BIG_URL)).headers["x-repo-commit"] == C2
    assert rig.hub.downloads() == before
    old = await rig.get(f"/{REPO}/resolve/{C1}/q/big.gguf")
    assert old.content == BIG
    assert rig.archive.store.ref_history(REPO, "main") == [C2, C1]


async def test_file_the_hub_refuses_comes_from_an_older_commit(rig: Rig) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    rig.hub.commits[C2] = {"config.json": b"v2"}
    rig.hub.refs["main"] = C2
    rig.later()
    await rig.archive.resolve(REPO, "main", None)
    rig.hub.status = 403
    resp = await rig.get(CONFIG_URL)
    assert resp.content == CONFIG
    assert resp.headers["x-repo-commit"] == C1
    exact = await rig.get(f"/{REPO}/resolve/{C2}/config.json")
    assert exact.status_code == 403


async def test_slow_hub_does_not_hold_up_archived_models(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    rig.later()
    monkeypatch.setattr(archive_mod, "PATIENCE_SECONDS", 0.01)
    release = asyncio.Event()
    real = rig.archive.hub.info

    async def slow(*args: Any) -> Any:
        await release.wait()
        return await real(*args)

    monkeypatch.setattr(rig.archive.hub, "info", slow)
    assert (await rig.get(CONFIG_URL)).content == CONFIG
    release.set()


async def test_nothing_archived_relays_the_hubs_answer(rig: Rig) -> None:
    rig.hub.status = 404
    resp = await rig.get(CONFIG_URL)
    assert resp.status_code == 404
    assert resp.headers["x-error-code"] == "RepoNotFound"
    rig.hub.status, rig.hub.down = None, True
    assert (await rig.get(CONFIG_URL)).status_code == 502


# --- metadata -----------------------------------------------------------------------


async def test_metadata_never_points_clients_at_xet(rig: Rig) -> None:
    rig.hub.page_size = 1  # several pages on the Hub, one here
    tree = await rig.get(f"/api/models/{REPO}/tree/main?recursive=true&expand=false")
    assert "xetHash" not in tree.text
    assert "link" not in tree.headers
    assert len(tree.json()) == 3
    token = await rig.get(f"/api/models/{REPO}/xet-read-token/{C1}")
    assert token.status_code == 404


async def test_tree_folders_info_and_paths(rig: Rig) -> None:
    top = await rig.get(f"/api/models/{REPO}/tree/main")
    assert [i["path"] for i in top.json()] == ["config.json", "q"]
    sub = await rig.get(f"/api/models/{REPO}/tree/main/q")
    assert [i["path"] for i in sub.json()] == ["q/big.gguf"]
    assert (await rig.get(f"/api/models/{REPO}/tree/main/zz")).status_code == 404

    info = (await rig.get(f"/api/models/{REPO}?blobs=true")).json()
    assert info["siblings"][1]["lfs"]["sha256"] == sha256(BIG)
    for kw in (
        {"json": {"paths": ["config.json"]}},
        {"data": {"paths": "config.json"}},
    ):
        resp = await rig.http.post(f"/api/models/{REPO}/paths-info/main", **kw)
        assert [i["path"] for i in resp.json()] == ["config.json"]
    bad = await rig.http.post(
        f"/api/models/{REPO}/paths-info/main",
        content=b"{",
        headers={"Content-Type": "application/json"},
    )
    assert bad.status_code == 400


async def test_missing_file_is_answered_without_the_hub(rig: Rig) -> None:
    await rig.get(CONFIG_URL)
    before = len(rig.hub.requests)
    resp = await rig.get(f"/{REPO}/resolve/main/nope.json")
    assert resp.status_code == 404
    assert resp.headers["x-error-code"] == "EntryNotFound"
    assert len(rig.hub.requests) == before


async def test_revision_with_slashes(rig: Rig) -> None:
    rig.hub.refs["refs/pr/1"] = C1
    for form in ("refs%2Fpr%2F1", "refs/pr/1"):
        resp = await rig.get(f"/{REPO}/resolve/{form}/config.json")
        assert resp.content == CONFIG
    assert rig.archive.store.refs(REPO) == ["refs/pr/1"]


async def test_datasets_are_passed_on(rig: Rig) -> None:
    head = await rig.http.head("/datasets/a/b/resolve/main/x")
    assert head.status_code == 200
    assert head.headers["content-length"] == "7"
    assert head.headers["etag"] == '"e"'
    assert "location" not in head.headers
    assert "x-xet-hash" not in head.headers
    assert (await rig.get("/datasets/a/b/resolve/main/x")).content == b"dataset"
    json_file = await rig.get("/datasets/a/b/resolve/main/x.json")
    assert json_file.content == DATASET_JSON
    assert list((rig.root / "models").iterdir()) == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/repos/create",
        "/api/datasets/a/b/commit/main",
        "/api/datasets/owner/paths-info/commit/main",
        "/api/spaces/paths-info/name/commit/main",
        "/api/models/org/model/commit/main",
        "/api/models/org/model/settings",
        "/datasets/a/b",
        "/api/datasets/a/b/paths-info/..%2F..%2F..%2F..%2Frepos/create",
    ],
)
async def test_writes_are_not_passed_on(rig: Rig, path: str) -> None:
    rig.archive._own_token = "hf_good"  # noqa: S105
    resp = await rig.http.post(path, json={})
    assert resp.status_code in (403, 404)
    assert rig.hub.requests == []


async def test_own_token_is_only_for_reading_repositories(rig: Rig) -> None:
    rig.archive._own_token = "hf_good"  # noqa: S105
    await rig.get("/api/whoami-v2")
    await rig.http.post("/api/datasets/a/b/paths-info/main", json={"paths": []})
    await rig.get("/api/whoami-v2", headers={"Authorization": "Bearer hf_mine"})
    sent = [r.headers.get("authorization") for r in rig.hub.requests]
    assert sent == [None, "Bearer hf_good", "Bearer hf_mine"]


async def test_upstream_leading_back_here_is_an_error(rig: Rig) -> None:
    own = {LOOP_HEADER: rig.archive.hub.archive_id}
    assert (await rig.get(CONFIG_URL, headers=own)).status_code == 508


# --- names --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "repo", ["../x", "a/..", "a/b/c", "", "_/x", "a/.hidden", "a/b..c", "a/b c"]
)
def test_unsafe_repository_names_are_refused(repo: str) -> None:
    with pytest.raises(InvalidNameError):
        validate_repo(repo)


@pytest.mark.parametrize("path", ["", "/etc/passwd", "a/../b", "a//b", "a\0", "a\\b"])
def test_unsafe_file_paths_are_refused(path: str, tmp_path: Path) -> None:
    assert not valid_path(path)
    item = {"type": "file", "path": path, "oid": "a" * 40, "size": 1}
    assert entries_from_tree([item]) == {}
    with pytest.raises(InvalidNameError):
        ArchiveStore(tmp_path).file_path(REPO, C1, path)


async def test_traversal_requests_get_404(rig: Rig) -> None:
    for path in (
        f"/{REPO}/resolve/main/..%2f..%2fREADME.txt",
        "/%2e%2e/%2e%2e/resolve/main/README.txt",
        f"/{REPO}/resolve/main/",
        "/elsewhere",
    ):
        assert (await rig.get(path)).status_code == 404


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("bytes=-", None),
        ("bytes=5-2", None),
        ("bytes=0-0", (0, 1)),
        ("bytes=2-500", (2, 10)),
        ("bytes=-500", (0, 10)),
    ],
)
def test_parse_range(header: str | None, expected: tuple[int, int] | None) -> None:
    assert parse_range(header, 10) == expected


def test_hub_client_types() -> None:
    check: Callable[[str], bool] = HubClient(HUB).own_url
    assert check(f"{HUB}/api/x")
    assert not check("https://hub.test.evil/api")
