"""Looking after the archive: whole models, pinning, checks and deletion."""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

from llama_router import hf_download
from llama_router.background import drain
from llama_router.config import settings
from llama_router.dashboard import deps
from llama_router.dashboard.auth_core import AUTH_COOKIE, hash_password, sign_session
from llama_router.dashboard.middleware import invalidate_dashboard_user_count_cache
from llama_router.database import Database
from llama_router.hf_archive import store as store_mod
from llama_router.hf_archive.hub import HubError
from llama_router.hf_archive.keeper import BusyError, Keeper
from llama_router.hf_archive.store import Entry, NotArchivedError, hasher_for
from llama_router.provider_secrets import session_signing_key
from tests.test_hf_archive import (
    BIG,
    BIG_URL,
    C1,
    C2,
    CONFIG,
    CONFIG_URL,
    REPO,
    Rig,
    hub,
    rig,
    sha256,
)

__all__ = ["hub", "rig"]  # fixtures

DashClient = tuple[httpx.AsyncClient, Database]


@pytest.fixture
async def keeper(rig: Rig) -> AsyncIterator[Keeper]:
    keeper = Keeper(rig.archive)
    yield keeper
    await keeper.stop()


async def settled(keeper: Keeper) -> None:
    async with asyncio.timeout(10):
        while keeper._tasks:
            await asyncio.gather(*keeper._tasks)
    await drain()


async def model(keeper: Keeper) -> dict[str, Any]:
    (only,) = (await keeper.overview())["models"]
    assert isinstance(only, dict)
    return only


async def update_upstream(rig: Rig, files: dict[str, bytes]) -> None:
    rig.hub.commits[C2] = files
    rig.hub.refs["main"] = C2
    rig.later()


# --- whole models -----------------------------------------------------------------


async def test_archive_all_fetches_what_is_missing(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    before = await model(keeper)
    assert before["versions"][0]["files_archived"] == 1
    assert not before["versions"][0]["complete"]
    assert keeper.archive_all(REPO) is keeper.archive_all(REPO)
    await settled(keeper)
    version = (await model(keeper))["versions"][0]
    assert version["complete"]
    assert version["bytes_archived"] == version["bytes"] == len(BIG) + len(CONFIG)
    job = (await keeper.overview())["jobs"][0]
    assert (job["status"], job["files_done"]) == ("done", 2)
    assert rig.hub.downloads() == 2
    rig.hub.down = True
    assert (await rig.get(BIG_URL)).content == BIG


async def test_archive_all_reports_failure_and_can_be_repeated(
    rig: Rig, keeper: Keeper
) -> None:
    rig.hub.status = 404
    keeper.archive_all(REPO)
    await settled(keeper)
    job = (await keeper.overview())["jobs"][0]
    assert job["status"] == "failed"
    assert job["error"]
    rig.hub.status = None
    keeper.archive_all(REPO)
    await settled(keeper)
    assert (await keeper.overview())["jobs"][0]["status"] == "done"


async def test_archive_all_stops_when_the_disk_is_full(
    rig: Rig, keeper: Keeper
) -> None:
    rig.archive.min_free_bytes = 1 << 62
    keeper.archive_all(REPO)
    await settled(keeper)
    assert "disk" in (await keeper.overview())["jobs"][0]["error"]


async def test_gated_model_uses_the_keepers_token_only(rig: Rig) -> None:
    rig.hub.gated = True
    keeper = Keeper(rig.archive, token=rig.hub.good_token)
    keeper.archive_all(REPO)
    await settled(keeper)
    assert (await model(keeper))["versions"][0]["complete"]


# --- pinning ----------------------------------------------------------------------


async def test_pin_fixes_main_until_unpinned(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    await update_upstream(rig, {"config.json": b"new"})
    assert (await rig.get(CONFIG_URL)).content == b"new"
    await keeper.pin(REPO, "main", C1)
    assert (await rig.get(CONFIG_URL)).content == CONFIG
    assert (await model(keeper))["pins"] == {"main": C1}
    # A pin survives new answers from the Hub and a restart.
    rig.later()
    assert (await rig.get(CONFIG_URL)).content == CONFIG
    assert (await (await rig.reopen()).resolve(REPO, "main", None)).commit == C1
    # An exact version is still what it says.
    assert (await rig.get(f"/{REPO}/resolve/{C2}/config.json")).content == b"new"
    await keeper.pin(REPO, "main", None)
    assert (await rig.get(CONFIG_URL)).content == b"new"


async def test_pin_needs_an_archived_branch_and_version(
    rig: Rig, keeper: Keeper
) -> None:
    with pytest.raises(NotArchivedError):
        await keeper.pin(REPO, "main", C1)
    await rig.get(CONFIG_URL)
    with pytest.raises(NotArchivedError):
        await keeper.pin(REPO, "main", C2)


# --- deleting ---------------------------------------------------------------------


async def test_deleting_a_version_keeps_files_others_use(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    await update_upstream(rig, {"config.json": b"new", "q/big.gguf": BIG})
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    assert await keeper.remove(REPO, C1) == len(CONFIG)
    assert [v["commit"] for v in (await model(keeper))["versions"]] == [C2]
    rig.hub.down = True
    assert (await rig.get(BIG_URL)).content == BIG
    assert (await rig.get(CONFIG_URL)).content == b"new"


async def test_deleting_a_version_keeps_files_another_only_lists(
    rig: Rig, keeper: Keeper
) -> None:
    """Nobody has asked for the weights through the new version yet."""
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    await update_upstream(rig, {"config.json": b"new", "q/big.gguf": BIG})
    await rig.get(CONFIG_URL)
    await drain()
    assert (await model(keeper))["versions"][0]["complete"]
    assert await keeper.remove(REPO, C1) == len(CONFIG)
    rig.hub.down = True
    assert (await rig.get(BIG_URL)).content == BIG


async def test_no_download_starts_while_a_model_is_deleted(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    rig.archive.deleting.add(REPO)
    assert (await rig.get(BIG_URL)).status_code == 503
    with pytest.raises(BusyError):
        await keeper.remove(REPO, None)
    rig.archive.deleting.clear()
    assert (await rig.get(BIG_URL)).content == BIG


def test_recording_a_version_while_the_model_is_deleted(rig: Rig) -> None:
    store = rig.archive.store
    tree = rig.hub.tree(C1)
    stop = threading.Event()

    def record() -> None:
        while not stop.is_set():
            store.save_snapshot(REPO, C1, {"sha": C1}, tree)

    with ThreadPoolExecutor(1) as pool:
        recording = pool.submit(record)
        try:
            for _ in range(100):
                with contextlib.suppress(NotArchivedError):
                    store.remove(REPO)
        finally:
            stop.set()
        recording.result()


async def test_deleting_a_model_frees_everything(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    assert await keeper.remove(REPO, None) == len(BIG) + len(CONFIG)
    overview = await keeper.overview()
    assert (overview["models"], overview["used_bytes"]) == ([], 0)
    with pytest.raises(NotArchivedError):
        await keeper.remove(REPO, None)
    # And it can be archived again.
    assert (await rig.get(BIG_URL)).content == BIG


async def test_pinned_version_is_not_deleted(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    await keeper.pin(REPO, "main", C1)
    with pytest.raises(ValueError, match="pinned"):
        await keeper.remove(REPO, C1)
    with pytest.raises(NotArchivedError):
        await keeper.remove(REPO, C2)
    # Downloads already begun are not told that the model is gone.
    assert not rig.archive.deletions[REPO]
    assert (await rig.get(CONFIG_URL)).content == CONFIG


async def test_pin_survives_deleting_the_branchs_own_version(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    rig.hub.commits[C2] = {"config.json": b"other branch", "q/big.gguf": BIG}
    await rig.get(f"/{REPO}/resolve/{C2}/config.json")
    await drain()
    await keeper.pin(REPO, "main", C2)
    await keeper.remove(REPO, C1)
    assert (await model(keeper))["pins"] == {"main": C2}
    assert (await rig.get(CONFIG_URL)).content == b"other branch"


async def test_pinned_branch_never_means_another_version(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(BIG_URL)
    await drain()
    await update_upstream(rig, {"config.json": b"new", "q/big.gguf": BIG[::-1]})
    await rig.get(CONFIG_URL)
    await drain()
    await keeper.pin(REPO, "main", C2)
    rig.hub.down = True
    assert (await rig.get(BIG_URL)).status_code == 502


async def test_client_that_knew_a_model_before_it_was_deleted(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(CONFIG_URL)
    await drain()
    snap = await rig.archive.resolve(REPO, "main", None)
    await keeper.remove(REPO, None)
    with pytest.raises(HubError) as refused:
        await rig.archive.download(snap, snap.files["q/big.gguf"], None)
    assert refused.value.status == 503
    rig.archive.store.record_ref(REPO, "main", C1)
    assert not (rig.root / "models" / REPO).exists()
    # Asking anew records it again.
    assert (await rig.get(BIG_URL)).content == BIG


async def test_model_being_downloaded_is_not_deleted(rig: Rig, keeper: Keeper) -> None:
    rig.hub.gate = asyncio.Event()
    keeper.archive_all(REPO)
    await asyncio.sleep(0.05)
    with pytest.raises(BusyError):
        await keeper.remove(REPO, None)
    rig.hub.gate.set()
    await settled(keeper)


# --- checks -----------------------------------------------------------------------


async def test_check_notes_removal_and_return(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    await keeper.check()
    assert (await model(keeper))["status"]["code"] == 200
    rig.hub.status = 404
    await keeper.check()
    status = (await model(keeper))["status"]
    assert status["code"] == 404
    assert status["since"] <= time.time()
    # An outage says nothing about the model.
    rig.hub.status = 503
    await keeper.check()
    assert (await model(keeper))["status"] == status
    rig.hub.status = None
    await keeper.check()
    assert (await model(keeper))["status"]["code"] == 200


async def test_check_notes_gating(rig: Rig, keeper: Keeper) -> None:
    await rig.get(CONFIG_URL)
    rig.hub.gated = True
    await keeper.check()
    assert (await model(keeper))["status"]["code"] == 401


async def test_check_lists_files_that_vanished(rig: Rig, keeper: Keeper) -> None:
    await rig.get(BIG_URL)
    await drain()
    await update_upstream(rig, {"config.json": CONFIG})
    await keeper.check()
    found = await model(keeper)
    assert found["vanished"] == ["q/big.gguf"]
    assert [v["commit"] for v in found["versions"]] == [C2, C1]
    # The branch still means the version with files if the Hub goes away.
    rig.hub.down = True
    rig.later()
    assert (await rig.get(BIG_URL)).content == BIG


async def test_check_sets_damaged_files_aside_and_they_are_fetched_again(
    rig: Rig, keeper: Keeper
) -> None:
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    blob = rig.root / "blobs" / sha256(BIG)
    blob.write_bytes(bytes(len(BIG)))
    await keeper.check()  # stored just now: not due yet
    assert blob.exists()
    keeper.start_check()
    await asyncio.sleep(0)
    with pytest.raises(BusyError):
        keeper.start_check()
    await settled(keeper)
    assert not blob.exists()
    assert (rig.root / "damaged" / blob.name).exists()
    overview = await keeper.overview()
    assert overview["damaged"] == 1
    assert overview["models"][0]["versions"][0]["files_archived"] == 1
    assert (await rig.get(BIG_URL)).content == BIG
    assert rig.hub.downloads() == 3


async def test_check_goes_on_after_trouble_with_one_model(
    rig: Rig, keeper: Keeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.get(BIG_URL)
    await drain()
    (rig.root / "blobs" / sha256(BIG)).write_bytes(bytes(len(BIG)))
    (rig.root / "damaged").rmdir()  # made again when needed

    def refuse(*_args: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(rig.archive.store, "set_status", refuse)
    await keeper.check(everything=True)
    assert (await keeper.overview())["damaged"] == 1


async def test_check_leaves_a_file_that_was_just_replaced(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.get(BIG_URL)
    await drain()
    store, oid = rig.archive.store, sha256(BIG)
    store.blob_path(oid).write_bytes(bytes(len(BIG)))

    def replaced_meanwhile(oid: str, size: int) -> Any:
        store.part_path(oid).write_bytes(BIG)
        store.commit_part(oid)
        return hasher_for(oid, size)

    monkeypatch.setattr(store_mod, "hasher_for", replaced_meanwhile)
    assert store.check_blob(oid)
    assert store.blob_path(oid).read_bytes() == BIG
    assert store.damaged() == 0


async def test_blob_that_disappears_while_being_listed(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.get(BIG_URL)
    await drain()
    blobs = [rig.root / "blobs" / sha256(BIG), rig.root / "blobs" / ("0" * 64)]
    monkeypatch.setattr(Path, "iterdir", lambda _self: iter(blobs))
    assert rig.archive.store.used_bytes() == len(BIG)
    assert rig.archive.store.blobs_to_check(time.time() + 10) == [sha256(BIG)]


async def test_unreadable_file_does_not_stop_the_check(
    rig: Rig, keeper: Keeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.get(CONFIG_URL)
    await rig.get(BIG_URL)
    await drain()
    real, tried = rig.archive.store.check_blob, []

    def check(oid: str) -> bool:
        tried.append(oid)
        if len(tried) == 1:
            raise OSError("Input/output error")
        return real(oid)

    monkeypatch.setattr(rig.archive.store, "check_blob", check)
    await keeper.check(everything=True)
    assert len(tried) == 2
    assert (await keeper.overview())["unreadable"] == 1
    await keeper.check(everything=True)
    assert (await keeper.overview())["unreadable"] == 0


async def test_checked_files_are_not_due_again_soon(rig: Rig, keeper: Keeper) -> None:
    await rig.get(BIG_URL)
    await drain()
    store = rig.archive.store
    now = time.time()
    assert store.blobs_to_check(now + 10) == [sha256(BIG)]
    assert store.check_blob(sha256(BIG))
    assert store.blobs_to_check(now - 10) == []


async def test_regular_check_goes_on_after_a_failure(
    rig: Rig, keeper: Keeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llama_router.hf_archive.keeper.FIRST_CHECK_SECONDS", 0)
    monkeypatch.setattr("llama_router.hf_archive.keeper.CHECK_EVERY_SECONDS", 0.01)
    calls = asyncio.Queue[None]()

    async def check() -> None:
        calls.put_nowait(None)
        raise HubError(500, "broken")

    monkeypatch.setattr(keeper, "check", check)
    keeper.start()
    async with asyncio.timeout(5):
        await calls.get()
        await calls.get()


# --- the page and its API ---------------------------------------------------------


async def sign_in(client: httpx.AsyncClient, db: Database, *, admin: bool) -> None:
    user = await db.create_dashboard_user("u", hash_password("pw-123456789"), admin)
    invalidate_dashboard_user_count_cache()
    client.cookies.set(AUTH_COOKIE, sign_session(user, session_signing_key()))


@pytest.fixture
def running(keeper: Keeper, monkeypatch: pytest.MonkeyPatch) -> Keeper:
    monkeypatch.setattr(deps, "_hf_archive", keeper)
    return keeper


async def test_admin_manages_the_archive(
    rig: Rig, running: Keeper, dash_client: DashClient
) -> None:
    client, db = dash_client
    await sign_in(client, db, admin=True)
    assert "Archive all files" in (await client.get("/archive")).text
    resp = await client.post("/api/archive/models", json={"repo": REPO})
    assert resp.status_code == 202
    await settled(running)
    data = (await client.get("/api/archive")).json()
    assert data["models"][0]["versions"][0]["complete"]
    pin = {"repo": REPO, "commit": C1}
    assert (await client.post("/api/archive/pin", json=pin)).status_code == 200
    gone = await client.post("/api/archive/delete", json=pin)
    assert gone.status_code == 409
    await client.post("/api/archive/pin", json={"repo": REPO, "commit": None})
    assert (await client.post("/api/archive/check", json={})).status_code == 202
    await settled(running)
    gone = await client.post("/api/archive/delete", json=pin)
    assert gone.json() == {"freed_bytes": len(BIG) + len(CONFIG)}
    actions = {e["action"] for e in (await client.get("/api/audit")).json()["entries"]}
    assert {
        "hf_archive.archive_model",
        "hf_archive.pin",
        "hf_archive.check",
        "hf_archive.delete",
    } <= actions


async def test_others_can_only_look(running: Keeper, dash_client: DashClient) -> None:
    client, db = dash_client
    await sign_in(client, db, admin=False)
    page = await client.get("/archive")
    assert page.status_code == 200
    assert 'id="archive-add"' not in page.text
    assert (await client.get("/api/archive")).status_code == 200
    for path in ("models", "check", "pin", "delete"):
        resp = await client.post(f"/api/archive/{path}", json={"repo": REPO})
        assert resp.status_code == 403, path


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("models", {}, 400),
        ("models", {"repo": "../x"}, 400),
        ("models", {"repo": REPO, "revision": 3}, 400),
        ("pin", {"repo": REPO, "commit": "abc"}, 400),
        ("pin", {"repo": REPO, "commit": C1}, 404),
        ("delete", {"repo": REPO}, 400),
        ("delete", {"repo": REPO, "commit": None}, 404),
    ],
)
async def test_bad_requests(
    running: Keeper,
    dash_client: DashClient,
    path: str,
    body: dict[str, Any],
    status: int,
) -> None:
    client, db = dash_client
    await sign_in(client, db, admin=True)
    resp = await client.post(f"/api/archive/{path}", json=body)
    assert resp.status_code == status
    assert resp.json()["detail"]


async def test_page_when_the_archive_is_off(dash_client: DashClient) -> None:
    client, db = dash_client
    await sign_in(client, db, admin=True)
    page = await client.get("/archive")
    assert "The archive is off" in page.text
    assert not re.search(r"<script>\s*\(function\(\) \{\s*const READ_ONLY", page.text)
    assert (await client.get("/api/archive")).status_code == 409


# --- the router's own downloads ---------------------------------------------------


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "hf_models_dir", str(tmp_path / "models"))

    def no_hf() -> str:
        raise hf_download.HfError("the hf command was used")

    monkeypatch.setattr(hf_download, "hf_executable", no_hf)
    return tmp_path / "models"


async def test_router_downloads_go_through_the_archive(
    rig: Rig, keeper: Keeper, models: Path
) -> None:
    assert await hf_download.plan(REPO, "*.gguf", None, keeper) == [
        {"file": "q/big.gguf", "size": "10.2K"}
    ]
    said: list[str] = []
    paths = await hf_download.download(REPO, "*.gguf", None, said.append, keeper)
    assert paths == [models / "org__model/q/big.gguf"]
    assert paths[0].read_bytes() == BIG
    assert said[-1] == "downloading 100%"
    # One copy on disk.
    assert paths[0].samefile(rig.root / "blobs" / sha256(BIG))
    # Repeating it, even with the Hub gone, changes nothing.
    rig.hub.down = True
    rig.later()
    again = await hf_download.download(REPO, "*.gguf", None, None, keeper)
    assert again == paths
    assert list(paths[0].parent.iterdir()) == paths
    assert (await rig.get(BIG_URL)).content == BIG
    # Deleting the archived copy leaves the provider's file, and frees nothing.
    await drain()
    assert await keeper.remove(REPO, None) == 0
    assert paths[0].read_bytes() == BIG


async def test_repairing_a_damaged_file_repairs_the_providers_copy(
    rig: Rig, keeper: Keeper, models: Path
) -> None:
    await hf_download.download(REPO, "*", None, None, keeper)
    await drain()
    ours = models / "org__model/q/big.gguf"
    config = models / "org__model/config.json"
    config.unlink()  # deleted by its owner: not brought back
    for data in (BIG, CONFIG):
        path = (
            rig.root
            / "blobs"
            / next(
                e.oid
                for e in (await rig.archive.resolve(REPO, "main", None)).files.values()
                if e.size == len(data)
            )
        )
        path.write_bytes(bytes(len(data)))
    assert ours.read_bytes() != BIG  # the same file
    await keeper.check(everything=True)
    assert (await rig.get(BIG_URL)).content == BIG
    assert (await rig.get(CONFIG_URL)).content == CONFIG
    await drain()
    assert ours.read_bytes() == BIG
    assert ours.samefile(rig.root / "blobs" / sha256(BIG))
    assert not config.exists()


async def test_failed_repair_is_tried_again_at_the_next_check(
    rig: Rig, keeper: Keeper, models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (ours,) = await hf_download.download(REPO, "*.gguf", None, None, keeper)
    await drain()
    (rig.root / "blobs" / sha256(BIG)).write_bytes(bytes(len(BIG)))
    await keeper.check(everything=True)

    def refuse(*_args: object) -> None:
        raise OSError("read-only file system")

    with monkeypatch.context() as broken:
        broken.setattr(rig.archive.store, "export", refuse)
        assert (await rig.get(BIG_URL)).content == BIG
        await drain()
    assert ours.read_bytes() != BIG
    await keeper.check()
    assert ours.read_bytes() == BIG


async def test_download_replaces_an_older_file(
    rig: Rig, keeper: Keeper, models: Path
) -> None:
    old = models / "org__model/config.json"
    old.parent.mkdir(parents=True)
    old.write_text("old")
    await hf_download.download(REPO, "config.json", C1, None, keeper)
    assert old.read_bytes() == CONFIG


async def test_download_copies_where_links_do_not_work(
    rig: Rig, keeper: Keeper, models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Path) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr(Path, "hardlink_to", refuse)
    (path,) = await hf_download.download(REPO, "*.gguf", None, None, keeper)
    assert path.read_bytes() == BIG
    assert not path.samefile(rig.root / "blobs" / sha256(BIG))


def test_exporting_one_file_from_several_threads(rig: Rig, tmp_path: Path) -> None:
    store = rig.archive.store
    entry = Entry("m.gguf", sha256(BIG), len(BIG))
    store.blob_path(entry.oid).write_bytes(BIG)
    path = tmp_path / "out" / "m.gguf"

    def export(_: int) -> None:
        for _i in range(100):
            store.export(entry, path)
            path.unlink(missing_ok=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(export, range(3)))
    store.export(entry, path)
    assert path.read_bytes() == store.blob_path(entry.oid).read_bytes() == BIG
    assert list(path.parent.iterdir()) == [path]


async def test_download_failures_are_explained(
    rig: Rig, keeper: Keeper, models: Path
) -> None:
    with pytest.raises(hf_download.HfError, match="no files"):
        await hf_download.download(REPO, "*.bin", None, None, keeper)
    rig.hub.status = 404
    with pytest.raises(hf_download.HfError, match="gone"):
        await hf_download.plan(REPO, "*", C2, keeper)
    rig.hub.status = None
    # Without room in the archive the hf command takes over.
    rig.archive.min_free_bytes = 1 << 62
    with pytest.raises(hf_download.HfError, match="hf command was used"):
        await hf_download.download(REPO, "*.gguf", None, None, keeper)
    rig.archive.min_free_bytes = 0
    rig.hub.corrupt = True
    with pytest.raises(hf_download.HfError, match="hash"):
        await hf_download.download(REPO, "*.gguf", None, None, keeper)


async def test_pull_page_uses_the_archive(
    rig: Rig, running: Keeper, models: Path, dash_client: DashClient
) -> None:
    client, db = dash_client
    await sign_in(client, db, admin=True)
    assert (await client.get("/api/hf/env")).json()["hf_available"]
    listed = await client.post("/api/hf/files", json={"repo": REPO})
    assert listed.json()["model_files"] == ["q/big.gguf"]
    resp = await client.post("/api/hf/pull", json={"repo": REPO})
    assert resp.status_code == 200
    await drain()
    assert (models / "org__model/q/big.gguf").read_bytes() == BIG
