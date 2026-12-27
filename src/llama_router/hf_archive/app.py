"""The archive's HTTP server: set ``HF_ENDPOINT`` to it.

Models are archived as they are downloaded. Files that are not archived yet
stream to the client while they are stored. Metadata comes from what the
archive recorded, without the fields that would send clients to Hugging Face's
Xet storage and so around the archive.

Datasets, Spaces and other read-only Hub API calls are passed on and not kept.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote, unquote

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from .archive import Archive
from .hub import LOOP_HEADER, HubError
from .store import Entry, InvalidNameError, Snapshot, valid_path

logger = logging.getLogger(__name__)

_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
_MAX_POST_BYTES = 1024 * 1024
# Sent on from Hub replies that are passed through.
_PASSED_HEADERS = (
    "content-type",
    "content-range",
    "accept-ranges",
    "etag",
    "x-repo-commit",
    "x-linked-size",
    "x-linked-etag",
    "content-disposition",
)


def _header(value: str) -> str:
    """Fit for a header: latin-1, on one line."""
    return " ".join(value.encode("latin-1", "replace").decode("latin-1").split())


def _error(exc: HubError) -> Response:
    headers = {k.lower(): _header(v) for k, v in exc.headers.items()}
    headers.setdefault("x-error-message", _header(exc.message))
    return PlainTextResponse(exc.message, status_code=exc.status, headers=headers)


def _not_found(code: str, message: str, commit: str | None = None) -> Response:
    headers = {"X-Error-Code": code, "X-Error-Message": message}
    if commit:
        headers["X-Repo-Commit"] = commit
    return PlainTextResponse(message, status_code=404, headers=headers)


def client_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() or None if scheme.lower() == "bearer" else None


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """``(start, end)``, end exclusive, for a single satisfiable range.

    None means the whole file; ValueError that nothing in it was asked for."""
    match = _RANGE.fullmatch((header or "").strip())
    if match is None or not (match[1] or match[2]):
        return None
    if not match[1]:
        start, end = max(0, size - int(match[2])), size
    else:
        start = int(match[1])
        end = min(size, int(match[2]) + 1) if match[2] else size
    if match[1] and match[2] and int(match[2]) < start:
        return None
    if start >= size:
        raise ValueError("range starts after the end of the file")
    return start, end


def without_xet(value: Any) -> Any:
    """Hub metadata without the hashes that lead clients to Xet storage."""
    if isinstance(value, dict):
        return {k: without_xet(v) for k, v in value.items() if k != "xetHash"}
    if isinstance(value, list):
        return [without_xet(v) for v in value]
    return value


def tree_listing(
    tree: list[dict[str, Any]], folder: str, recursive: bool
) -> list[dict[str, Any]]:
    """The part of a recursive listing under *folder*."""
    prefix = f"{folder}/" if folder else ""
    return [
        without_xet(item)
        for item in tree
        if str(item.get("path", "")).startswith(prefix)
        and (recursive or "/" not in str(item["path"])[len(prefix) :])
    ]


class _Path:
    """A request path split before decoding, so ``refs%2Fpr%2F1`` stays one
    part."""

    def __init__(self, request: Request) -> None:
        raw = request.scope.get("raw_path") or quote(request.url.path).encode()
        text = raw.decode("latin-1").partition("?")[0]
        self.parts = [unquote(p) for p in text.strip("/").split("/")]

    def split_at(self, word: str) -> tuple[str, list[str]] | None:
        """``owner/name/<word>/rest`` as (repo, rest); the owner is optional."""
        for i in (1, 2):
            if len(self.parts) > i and self.parts[i] == word:
                return "/".join(self.parts[:i]), self.parts[i + 1 :]
        return None


def _revision(rest: list[str]) -> tuple[str, list[str]]:
    """The revision a path starts with, and what follows it."""
    if len(rest) >= 3 and rest[0] == "refs" and rest[1] in ("pr", "convert"):
        return "/".join(rest[:3]), rest[3:]
    return (rest[0], rest[1:]) if rest else ("main", [])


def _file_headers(snap: Snapshot, entry: Entry) -> dict[str, str]:
    name = entry.path.rpartition("/")[2]
    return {
        "ETag": entry.etag,
        "X-Repo-Commit": snap.commit,
        "X-Linked-ETag": entry.etag,
        "X-Linked-Size": str(entry.size),
        "Accept-Ranges": "bytes",
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(name, safe='')}",
    }


async def _resolve_file(
    request: Request, archive: Archive, repo: str, rest: list[str]
) -> Response:
    revision, parts = _revision(rest)
    path = "/".join(parts)
    if not valid_path(path):
        return _not_found("EntryNotFound", "Entry not found")
    token = client_token(request)
    snap = await archive.resolve(repo, revision, token)
    entry = snap.files.get(path)
    if entry is None:
        return _not_found("EntryNotFound", "Entry not found", snap.commit)
    head = request.method == "HEAD"
    if await archive.archived(snap, entry):
        if head:
            return _head(revision, snap, entry)
        return _send_blob(request, archive, snap, entry)
    older = await archive.fallback(repo, revision, path)
    try:
        if head:
            # Clients believe this reply about the file they then download, so
            # find out now whether it can be had.
            await archive.check_file(snap, entry, token, patient=older is None)
            return _head(revision, snap, entry)
        await archive.check_access(snap, token)
        return await _send_download(request, archive, snap, entry, token)
    except (HubError, TimeoutError) as exc:
        # The rest of a file begun earlier must not come from another version.
        if older is None or "range" in request.headers:
            raise
        logger.info(
            "Serving archived %s %s from commit %s: %s",
            repo,
            path,
            older[0].commit[:12],
            exc or "Hugging Face is slow to answer",
        )
        if head:
            return _head(revision, *older)
        return _send_blob(request, archive, *older)


def _head(revision: str, snap: Snapshot, entry: Entry) -> Response:
    headers = _file_headers(snap, entry)
    if revision != snap.commit:
        # On to the exact version, so that the download, and any continuation
        # of it, gets the file described here even if the branch moves. A
        # relative address works behind any proxy; huggingface_hub follows it.
        url = f"/{snap.repo}/resolve/{snap.commit}/{quote(entry.path)}"
        return Response(status_code=307, headers={**headers, "Location": url})
    return Response(
        headers={
            **headers,
            "Content-Length": str(entry.size),
            "Content-Type": "application/octet-stream",
        }
    )


def _send_blob(
    request: Request, archive: Archive, snap: Snapshot, entry: Entry
) -> Response:
    if archive.was_corrupt(entry):
        # Ignores Range; see was_corrupt.
        return StreamingResponse(
            archive.store.read_blob(entry),
            headers={
                **_file_headers(snap, entry),
                "Content-Length": str(entry.size),
            },
            media_type="application/octet-stream",
        )
    return FileResponse(  # answers Range and If-Range
        archive.store.blob_path(entry.oid),
        media_type="application/octet-stream",
        headers=_file_headers(snap, entry),
    )


async def _send_download(
    request: Request,
    archive: Archive,
    snap: Snapshot,
    entry: Entry,
    token: str | None,
) -> Response:
    if_range = request.headers.get("if-range")
    wanted = None
    if if_range in (None, entry.etag) and not archive.was_corrupt(entry):
        try:
            wanted = parse_range(request.headers.get("range"), entry.size)
        except ValueError:
            return Response(
                status_code=416, headers={"Content-Range": f"bytes */{entry.size}"}
            )
    start, end = wanted or (0, entry.size)
    headers = {**_file_headers(snap, entry), "Content-Length": str(end - start)}
    if wanted:
        headers["Content-Range"] = f"bytes {start}-{end - 1}/{entry.size}"
    status = 206 if wanted else 200

    download = await archive.download(snap, entry, token)
    # Too far ahead of the download to wait for, or not being archived.
    if download is None or start > download.readable + archive.MAX_WAIT_BYTES:
        body = await _direct(archive, snap, entry, token, (start, end))
    else:
        body = download.read(start, end)
    return StreamingResponse(
        body,
        status_code=status,
        headers=headers,
        media_type="application/octet-stream",
    )


async def _direct(
    archive: Archive,
    snap: Snapshot,
    entry: Entry,
    token: str | None,
    span: tuple[int, int],
) -> AsyncIterator[bytes]:
    """The file straight from the Hub, without storing it."""
    start, end = span
    whole = start == 0 and end == entry.size
    context = archive.hub.stream(
        archive.hub.file_url(snap.repo, snap.commit, entry.path),
        archive.token_for(token),
        headers={} if whole else {"Range": f"bytes={start}-{end - 1}"},
    )
    resp = await context.__aenter__()
    if not whole and resp.status_code != 206:
        await context.__aexit__(None, None, None)
        raise HubError(502, "Hugging Face ignored the requested range")

    async def body() -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await context.__aexit__(None, None, None)

    return body()


# --- metadata -------------------------------------------------------------------


def _tree_items(archive: Archive, snap: Snapshot) -> list[dict[str, Any]]:
    return archive.store.raw_tree(snap.repo, snap.commit)


async def _model_info(
    request: Request, archive: Archive, repo: str, revision: str
) -> Response:
    snap = await archive.resolve(repo, revision, client_token(request))
    info = without_xet(snap.info)
    if request.query_params.get("blobs", "").lower() in ("1", "true"):
        tree = await asyncio.to_thread(_tree_items, archive, snap)
        by_path = {i.get("path"): i for i in tree if i.get("type") == "file"}
        siblings = []
        for sibling in info.get("siblings") or []:
            item = by_path.get(sibling.get("rfilename"), {})
            extra = {"size": item.get("size"), "blobId": item.get("oid")}
            if lfs := item.get("lfs"):
                extra["lfs"] = {
                    "sha256": lfs.get("oid"),
                    "size": lfs.get("size"),
                    "pointerSize": lfs.get("pointerSize"),
                }
            siblings.append({**sibling, **extra})
        info["siblings"] = siblings
    return JSONResponse(info, headers={"X-Repo-Commit": snap.commit})


async def _model_tree(
    request: Request, archive: Archive, repo: str, rest: list[str]
) -> Response:
    revision, parts = _revision(rest)
    snap = await archive.resolve(repo, revision, client_token(request))
    tree = await asyncio.to_thread(_tree_items, archive, snap)
    folder = "/".join(p for p in parts if p)
    recursive = request.query_params.get("recursive", "").lower() in ("1", "true")
    listing = tree_listing(tree, folder, recursive)
    if folder and not listing:
        return _not_found("EntryNotFound", "Entry not found", snap.commit)
    return JSONResponse(listing, headers={"X-Repo-Commit": snap.commit})


async def _paths_info(
    request: Request, archive: Archive, repo: str, rest: list[str]
) -> Response:
    revision, _ = _revision(rest)
    body = await _small_body(request)
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            data = json.loads(body)
        except ValueError:
            return PlainTextResponse("invalid JSON", status_code=400)
        wanted = data.get("paths") if isinstance(data, dict) else None
        paths = [wanted] if isinstance(wanted, str) else wanted
    else:
        paths = list((await request.form()).getlist("paths"))
    if not isinstance(paths, list):
        return PlainTextResponse("paths is required", status_code=400)
    snap = await archive.resolve(repo, revision, client_token(request))
    tree = await asyncio.to_thread(_tree_items, archive, snap)
    asked = {str(p).strip("/") for p in paths}
    return JSONResponse([without_xet(i) for i in tree if i.get("path") in asked])


async def _small_body(request: Request) -> bytes:
    size = 0
    chunks = []
    async for chunk in request.stream():
        size += len(chunk)
        if size > _MAX_POST_BYTES:
            raise HubError(413, "request body too large")
        chunks.append(chunk)
    body = b"".join(chunks)
    request._body = body  # lets request.form() read it again
    return body


async def _model_api(request: Request, archive: Archive, parts: list[str]) -> Response:
    """``/api/models/...`` for one model; None of it asks for a token."""
    for i in (1, 2):
        if len(parts) <= i:
            break
        repo, action, rest = "/".join(parts[:i]), parts[i], parts[i + 1 :]
        if request.method == "POST":
            if action == "paths-info":
                return await _paths_info(request, archive, repo, rest)
            continue
        if action == "revision" and rest:
            return await _model_info(request, archive, repo, "/".join(rest))
        if action == "tree" and rest:
            return await _model_tree(request, archive, repo, rest)
        if action == "refs" and not rest:
            return JSONResponse(await archive.refs(repo, client_token(request)))
        if action.startswith("xet-"):
            return _not_found("EntryNotFound", "Xet is not available here")
    if request.method != "POST" and len(parts) in (1, 2) and parts[0]:
        return await _model_info(request, archive, "/".join(parts), "main")
    return await _pass_on(request, archive)


# --- everything else --------------------------------------------------------------


def _only_reads(parts: list[str]) -> bool:
    """Whether a POST is the one kind that asks and changes nothing:
    ``/api/datasets/<owner>/<name>/paths-info/<revision>``. By position, since
    a repository can be called "paths-info" too."""
    return (
        parts[0] == "api"
        and parts[1:2] in (["datasets"], ["spaces"])
        and len(parts) > 5
        and parts[4] == "paths-info"
    )


async def _pass_on(request: Request, archive: Archive) -> Response:
    """Forward a read-only request to the Hub without keeping the answer."""
    raw = (request.scope.get("raw_path") or quote(request.url.path).encode()).decode(
        "latin-1"
    )
    url = raw.partition("?")[0]
    if not url.startswith("/") or url.startswith("//"):
        return _not_found("EntryNotFound", "Not found")
    parts = [s for p in _Path(request).parts for s in p.split("/")]
    if "." in parts or ".." in parts:
        return _not_found("EntryNotFound", "Not found")
    if request.method == "POST" and not _only_reads(parts):
        return _error(HubError(403, "The archive is read-only"))
    # The archive's own token is for reading repositories. Anything else, such
    # as "whoami", would tell clients about the account it belongs to.
    token = client_token(request)
    if parts[0] != "api" or parts[1:2] in (["models"], ["datasets"], ["spaces"]):
        token = archive.token_for(token)
    if query := request.url.query:
        url = f"{url}?{query}"
    headers = {
        k: v
        for k in ("range", "accept", "content-type")
        if (v := request.headers.get(k)) is not None
    }
    body = await _small_body(request) if request.method == "POST" else None
    head = request.method == "HEAD"
    context = archive.hub.stream(
        url,
        token,
        method=request.method,
        headers=headers,
        content=body,
        follow_redirects=not head,
    )
    resp = await context.__aenter__()
    out = _passed_headers(resp.headers)
    if head:
        # The redirect that carries a file's metadata: answer for its target,
        # which the client would otherwise fetch from Hugging Face directly.
        await context.__aexit__(None, None, None)
        linked = resp.headers.get("x-linked-size")
        out["Content-Length"] = linked or resp.headers.get("content-length", "0")
        if etag := resp.headers.get("x-linked-etag"):
            out["ETag"] = etag
        return Response(headers=out)
    # Only the Hub's own answers: a repository's JSON files stay as they are.
    is_json = resp.headers.get("content-type", "").startswith("application/json")
    if parts[0] == "api" and is_json:
        try:
            await resp.aread()
            data = resp.json()
        except ValueError as exc:
            raise HubError(502, "Hugging Face sent an unreadable reply") from exc
        finally:
            await context.__aexit__(None, None, None)
        if link := resp.headers.get("link"):
            # Later pages come through here too.
            own = str(request.base_url).rstrip("/")
            out["Link"] = link.replace(archive.hub.base_url, own)
        out.pop("content-type", None)
        return JSONResponse(without_xet(data), headers=out)

    async def stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await context.__aexit__(None, None, None)

    if length := resp.headers.get("content-length"):
        out["Content-Length"] = length
    return StreamingResponse(stream(), status_code=resp.status_code, headers=out)


def _passed_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k: _header(v) for k in _PASSED_HEADERS if (v := headers.get(k)) is not None}


async def _handle(request: Request) -> Response:
    archive: Archive = request.app.state.archive
    path = _Path(request)
    parts = path.parts
    if request.headers.get(LOOP_HEADER) == archive.hub.archive_id:
        return _error(HubError(508, "The archive's upstream leads back to itself"))
    try:
        if parts == [""]:
            return PlainTextResponse(
                "llama-router Hugging Face archive. Set HF_ENDPOINT to this address.\n"
            )
        if parts[:2] == ["api", "models"] and len(parts) > 2:
            return await _model_api(request, archive, parts[2:])
        if parts[0] in ("api", "datasets", "spaces"):
            return await _pass_on(request, archive)
        if request.method != "POST" and (found := path.split_at("resolve")):
            return await _resolve_file(request, archive, *found)
    except HubError as exc:
        return _error(exc)
    except InvalidNameError as exc:
        return _not_found("RepoNotFound", str(exc))
    except TimeoutError:
        return _error(HubError(504, "Hugging Face took too long to answer"))
    return _not_found("EntryNotFound", "Not served by this archive")


def create_app(archive: Archive) -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        await archive.start()
        try:
            yield
        finally:
            await archive.close()

    app = Starlette(
        routes=[Route("/{path:path}", _handle, methods=["GET", "HEAD", "POST"])],
        lifespan=lifespan,
    )
    app.state.archive = archive
    return app
