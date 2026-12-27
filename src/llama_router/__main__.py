"""Entrypoint: runs the dashboard, Ollama API and OpenAI API servers."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
from collections.abc import Iterator

import httpx
import uvicorn

from . import __version__, background, router_identity
from .alerts import LagWatch, alerts, periodic_checks
from .api import deps as api_deps
from .api.app import app as api_app
from .auto_benchmark import AutoBenchmarker
from .catalog_digest import CatalogDigest
from .config import settings
from .dashboard import deps as dash_deps
from .dashboard.app import app as dash_app
from .dashboard.initial_admin import ensure_initial_admin
from .dashboard.oidc import CALLBACK_PATH, OIDCConfig
from .database import Database
from .hf_archive import archive_from_settings, keeper_from_settings
from .hf_archive.app import create_app as create_hf_archive
from .hf_archive.keeper import Keeper
from .key_lifecycle import IdleSweep
from .llamacpp_api import deps as lcpp_deps
from .llamacpp_api.app import app as lcpp_app
from .provider_manager import ProviderManager
from .request_logger import (
    attach_pricer,
    attach_stats,
    start_log_writer,
    stop_log_writer,
)
from .router import Router
from .sentry import init_sentry
from .shared_port import SharedPortApp
from .single_process import LOOP_LAG, ProcessLease
from .spend import tracker_for
from .worker_link.worker import WorkerLinkManager

logger = logging.getLogger("llama_router")

# Requests a health checker polls: liveness on the dashboard port and the
# provider summary on every API port.
_HEALTH_PATHS = frozenset({"/health", "/healthz"})


class QuietHealthChecks(logging.Filter):
    """Drops uvicorn access-log lines for health checks that succeeded.

    uvicorn logs each request as ``%s - "%s %s HTTP/%s" %d`` with the client,
    method, path, HTTP version and status as arguments. A ``GET`` of a health
    path that answered 2xx is dropped; anything else, including a failing
    health check, is logged as usual.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        _client, method, path, _version, status = args
        if method != "GET" or not isinstance(status, int):
            return True
        if str(path).partition("?")[0] not in _HEALTH_PATHS:
            return True
        return not 200 <= status < 300


class HideSignedUrls(logging.Filter):
    """Drops the query from the URLs httpx logs for Hugging Face's CDN."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                a.copy_with(query=None)
                if isinstance(a, httpx.URL) and a.host.endswith(".hf.co")
                else a
                for a in record.args
            )
        return True


class _Server(uvicorn.Server):
    """A uvicorn server that leaves signal handling to ``run``.

    Each uvicorn server installs its own SIGINT/SIGTERM handlers, so with
    several in one process only the last one sees the signal, and on exit it
    re-raises it with the default handler, killing the process before the
    database and links are closed.
    """

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class ServerStartupError(RuntimeError):
    """A server could not start (uvicorn exits when it cannot bind)."""


async def serve_all(servers: list[_Server]) -> None:
    """Run *servers* until they stop. If one cannot start, the others are
    stopped and ServerStartupError is raised."""

    async def serve(server: _Server) -> None:
        try:
            await server.serve()
        except SystemExit as exc:
            for other in servers:
                other.should_exit = True
            cfg = server.config
            raise ServerStartupError(
                f"could not start the server on {cfg.host}:{cfg.port}"
            ) from exc

    try:
        async with asyncio.TaskGroup() as tg:
            for s in servers:
                tg.create_task(serve(s))
    except ExceptionGroup as group:
        failed = [e for e in group.exceptions if isinstance(e, ServerStartupError)]
        if failed:
            raise failed[0] from None
        raise


def _log_oidc_config() -> None:
    cfg = OIDCConfig.from_settings(settings)
    if not cfg.enabled:
        return
    problems = cfg.problems()
    if problems:
        for p in problems:
            logger.error("OIDC sign-in disabled: %s", p)
        if cfg.only:
            logger.error(
                "LLAMA_ROUTER_OIDC_ONLY is ignored while OIDC is misconfigured; "
                "password sign-in stays enabled"
            )
        return
    if cfg.only and not cfg.admin_group:
        logger.error(
            "LLAMA_ROUTER_OIDC_ONLY is ignored without LLAMA_ROUTER_OIDC_ADMIN_GROUP; "
            "password sign-in stays enabled so an administrator can sign in"
        )
    callback = (
        cfg.redirect_base_url + CALLBACK_PATH
        if cfg.redirect_base_url
        else f"https://<dashboard host>{CALLBACK_PATH}"
    )
    logger.info(
        "OIDC sign-in enabled: issuer %s, callback %s, admin group %s%s",
        cfg.issuer,
        callback,
        repr(cfg.admin_group) if cfg.admin_group else "(none)",
        ", password sign-in disabled" if not cfg.password_login_enabled else "",
    )
    for w in cfg.warnings():
        logger.error("OIDC: %s", w)


async def _warn_if_anonymous(db: Database) -> None:
    if await db.get_allow_unauthenticated():
        logger.warning(
            "Unauthenticated API access is ON: anyone who can reach the API "
            "ports can use every provider. Turn it off on the dashboard's "
            "API Keys tab once clients have keys."
        )


async def run() -> int:
    init_sentry()
    _log_oidc_config()

    db = Database()
    await db.connect()
    # Warns when another router process already uses this database.
    lease = ProcessLease(db)
    await lease.start()
    LOOP_LAG.start()
    try:
        return await _serve(db)
    finally:
        # Also when start-up fails: a lease left behind would make the
        # next start look like a second process.
        await LOOP_LAG.stop()
        await lease.stop()
        await db.close()


async def _archive_server() -> tuple[_Server, Keeper] | None:
    """The Hugging Face archive's server, or None when it is off or has
    nowhere to store models: routing goes on without it."""
    if not settings.hf_archive_enabled:
        return None
    archive = archive_from_settings()
    try:
        await archive.start()
    except OSError as exc:
        logger.error("Hugging Face archive is off: %s", exc)
        await archive.close()
        return None
    # httpx logs every URL, and those of Hugging Face's CDN are signed.
    logging.getLogger("httpx").addFilter(HideSignedUrls())
    keeper = keeper_from_settings(archive)
    keeper.start()
    server = _Server(
        uvicorn.Config(
            create_hf_archive(archive),
            host=settings.hf_archive_host,
            port=settings.hf_archive_port,
            log_level="info",
            # A client in the middle of a large file must not hold up a
            # restart; the archive's own download resumes afterwards.
            timeout_graceful_shutdown=5,
        )
    )
    return server, keeper


async def _serve(db: Database) -> int:
    """Start everything on *db* and serve until told to stop."""
    # Before any provider is contacted: relayed requests carry the ID.
    rid = await router_identity.load(db)
    logger.info("Router ID %s", rid)
    await ensure_initial_admin(db, settings.admin_username, settings.admin_password)
    await _warn_if_anonymous(db)

    pm = ProviderManager(db)
    await pm.start()

    worker_link = WorkerLinkManager(db, pm)
    await worker_link.reload()

    rt = Router(db, pm)
    pm.attach_router(rt)
    attach_stats(pm.stats)
    attach_pricer(rt.price_for)
    start_log_writer()
    # Build the first routing table before any API accepts requests.
    await rt.start()
    # Today's spend and tokens of every key and user active today, so their
    # first requests after a restart need no query.
    try:
        await tracker_for(db).seed_today()
    except Exception:
        logger.warning("Could not load today's usage totals", exc_info=True)
    auto_bench = AutoBenchmarker(db, pm)
    await auto_bench.start()
    idle_sweep = IdleSweep(db)
    idle_sweep.start()
    catalog_digest = CatalogDigest(db)
    catalog_digest.start()
    lag_watch = LagWatch()
    alerts.start_checks(lambda: periodic_checks(db, LOOP_LAG, lag_watch))

    api_deps.init(db, pm, rt)
    dash_deps.init(db, pm)
    dash_deps.init_worker_link(worker_link)
    dash_deps.init_auto_benchmark(auto_bench)
    lcpp_deps.init(db, pm, rt)

    dashboard_asgi = (
        SharedPortApp(dash_app, api_app, lcpp_app)
        if settings.api_on_dashboard_port
        else dash_app
    )
    dashboard_config = uvicorn.Config(
        dashboard_asgi,
        host=settings.dashboard_host,
        port=settings.dashboard_port,
        log_level="info",
    )
    api_config = uvicorn.Config(
        api_app,
        host=settings.api_host,
        port=settings.api_port,
        log_level="info",
    )
    lcpp_config = uvicorn.Config(
        lcpp_app,
        host=settings.llamacpp_host,
        port=settings.llamacpp_port,
        log_level="info",
    )

    servers = [
        _Server(dashboard_config),
        _Server(api_config),
        _Server(lcpp_config),
    ]

    archive = await _archive_server()
    if archive is not None:
        servers.append(archive[0])
    dash_deps.init_hf_archive(archive[1] if archive else None)

    logger.info(
        "Starting llama-router: dashboard on :%d, Ollama API on :%d, "
        "OpenAI API on :%d, Hugging Face archive %s",
        settings.dashboard_port,
        settings.api_port,
        settings.llamacpp_port,
        f"on {settings.hf_archive_host}:{settings.hf_archive_port}"
        if archive is not None
        else "off",
    )

    if settings.api_on_dashboard_port:
        logger.info(
            "Ollama API, OpenAI API and worker links also served on dashboard port :%d",
            settings.dashboard_port,
        )

    if settings.quiet_health_checks:
        # After the uvicorn configs: each one reconfigures uvicorn's loggers.
        logging.getLogger("uvicorn.access").addFilter(QuietHealthChecks())

    def stop(sig: signal.Signals) -> None:
        logger.info("Received %s, shutting down", sig.name)
        for s in servers:
            s.should_exit = True

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop, sig)

    try:
        await serve_all(servers)
    except ServerStartupError as exc:
        logger.error("Shutting down: %s", exc)
        return 1
    finally:
        if archive is not None:
            await archive[1].stop()
        await worker_link.stop()
        await auto_bench.stop()
        await idle_sweep.stop()
        await catalog_digest.stop()
        await alerts.stop()
        await rt.stop()
        await pm.worker_hub.close_all()
        await pm.stop()
        # Pending log rows and other after-response writes go before the
        # database closes.
        await background.drain()
        await stop_log_writer()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llama-router",
        description="Route Ollama and OpenAI API requests across LLM backends.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--reset-dashboard-second-factor",
        metavar="USERNAME",
        help="Remove a local user's second factor and revoke their sessions",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.reset_dashboard_second_factor:
        from .dashboard.mfa_recovery import reset_second_factor

        return asyncio.run(reset_second_factor(args.reset_dashboard_second_factor))
    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
