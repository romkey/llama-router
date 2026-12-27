import ipaddress
import re
from email.utils import parseaddr
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings
from sqlalchemy.engine import make_url
from sqlalchemy.engine.url import URL

MIN_SESSION_SECRET_LENGTH = 32


class Settings(BaseSettings):
    database_path: str = "llama_router.db"
    """Used when ``database_url`` is empty: SQLite file path for the default URL."""

    database_url: str = ""
    """Async SQLAlchemy URL, e.g. ``sqlite+aiosqlite:///...``, ``postgresql+asyncpg://...``."""
    dashboard_host: str = "0.0.0.0"  # noqa: S104  # containers bind all interfaces
    dashboard_port: int = 80
    api_host: str = "0.0.0.0"  # noqa: S104  # containers bind all interfaces
    api_port: int = 11434
    llamacpp_host: str = "0.0.0.0"  # noqa: S104  # containers bind all interfaces
    llamacpp_port: int = 8080
    # Also serve the Ollama and OpenAI APIs and the worker socket on the
    # dashboard port. Their own ports keep listening either way.
    api_on_dashboard_port: bool = False
    health_check_interval_seconds: int = 30
    # Leave successful GET /healthz and GET /health requests out of the access
    # log, so a container or load-balancer health check polling every few
    # seconds does not fill it. Failures are still logged.
    quiet_health_checks: bool = False
    # Proxies whose X-Forwarded-For header is believed, as IPs or CIDRs
    # separated by commas. Empty: the header is ignored and the TCP peer is
    # the client.
    trusted_proxies: str = ""
    # Request log rows older than this many days are deleted (0 keeps them all).
    request_log_retention_days: float = 30.0
    # Days audit trail entries are kept (0: forever); pruned with the
    # request log.
    audit_retention_days: int = 365
    # Webhook alerts: a JSON POST here when something needs attention
    # (empty: off), and which events (comma-separated names, or "all").
    alert_webhook_url: str = ""
    alert_events: str = "all"
    # Outgoing email, for the digests of provider and model changes users
    # choose on their Account page. An empty host turns email off.
    smtp_host: str = ""
    smtp_port: int = 587
    # "starttls" (usually port 587), "tls" (usually 465) or "none".
    smtp_security: Literal["starttls", "tls", "none"] = "starttls"
    smtp_username: str = ""
    smtp_password: str = ""
    # Sender: an address, or "Name <address>". Required with smtp_host.
    smtp_from: str = ""
    # Hour of the day (server time zone) from which digests go out; weekly
    # ones on Mondays.
    digest_hour: int = Field(default=8, ge=0, le=23)
    # Days recorded provider and model changes are kept (0: forever).
    catalog_changes_retention_days: int = 365
    # A read timeout on a request that asked for more output tokens than this
    # is blamed on the request, not the provider, so it does not count
    # toward the provider's circuit breaker.
    circuit_timeout_max_tokens: int = 4096
    # Re-probe a provider's endpoints when the last probe is older than this
    # (0 turns periodic re-probing off; probes on add, edit and recovery stay).
    probe_max_age_hours: float = 24.0
    # Probe providers automatically (on add, edit, recovery and when stale).
    auto_probe_enabled: bool = True
    # Serve Ollama API requests (/api/chat, /api/generate, /api/embed) from
    # OpenAI-style providers too, translating both ways.
    ollama_api_translation: bool = True
    benchmark_prompt: str = "Write a short sentence about the weather."
    # Idle auto-benchmarking. Defaults for the dashboard settings of the same
    # name; the dashboard values win once saved.
    auto_benchmark_enabled: bool = True
    # A provider counts as idle after this long without a proxied request.
    auto_benchmark_idle_seconds: int = 300
    # Benchmarks older than this are run again.
    auto_benchmark_max_age_days: float = 7.0
    # How often the scheduler looks for work.
    auto_benchmark_check_seconds: int = 60
    # Providers benchmarked at once (each provider runs one at a time).
    auto_benchmark_concurrency: int = 1
    # Session affinity: keep each conversation on the provider that served it,
    # so the backend's prompt cache stays warm. An API key can override
    # the enabled flag.
    session_affinity_enabled: bool = True
    # A session forgets its provider after this long without a request.
    session_affinity_ttl_seconds: int = 1800
    # Most sessions remembered at once; the least recently used go first.
    session_affinity_max_sessions: int = 10000
    # Most sessions one API key (or one client address, without a key) may
    # hold, so one client cannot push everyone else's sessions out.
    session_affinity_max_sessions_per_key: int = 200
    # Move a session off its provider when the extra wait in that provider's
    # queue would cost more than re-reading the conversation's prompt
    # elsewhere. False keeps a session on its provider whatever the queue.
    session_affinity_cache_aware: bool = True
    # Other providers a request may fail over to when its provider fails it (a
    # connection error, a timeout, HTTP 401, 403, 404, 408, 429, 500, 502, 503
    # or 504) before anything was sent to the client. 0: none.
    upstream_failover_attempts: int = 2
    # New requests avoid a provider's model once a streamed request to it has
    # waited this long in silence (or three times its usual wait, if longer), without
    # waiting for the read timeout. 0: off.
    stall_seconds: float = 60.0
    # Check models that failed on local providers with one token of inference,
    # to notice when they work again. False: let a live request try instead.
    recovery_probe_enabled: bool = True
    # Longest a key's decision policy (tiered routing, gates) may take before
    # the request goes on without it.
    decision_policy_timeout_seconds: float = 3.0
    # Request limits (see limits.py). For the sizes and counts, 0 means no limit.
    max_body_bytes: int = 10 * 1024 * 1024
    """Largest request body on the API and dashboard ports; larger gets 413."""
    max_media_body_bytes: int = 50 * 1024 * 1024
    """Largest request body for the /v1/audio/ and /v1/images/ endpoints."""
    max_n: int = 4
    """``n`` and ``best_of`` on chat and completion requests are capped at this."""
    max_tokens_cap: int = 32768
    """Output-token fields (``max_tokens``, ``max_completion_tokens``,
    ``max_output_tokens``, Ollama's ``num_predict``) are capped at this."""
    upstream_max_concurrency: int = 256
    """Upstream calls in flight at once across all clients."""
    upstream_max_concurrency_per_key: int = 32
    """Upstream calls in flight at once for one API key."""
    upstream_queue_timeout_seconds: float = 30.0
    """How long a request waits for a free upstream slot before 429."""
    max_streams_per_key: int = 16
    """Streamed responses open at once for one API key; more get 429."""
    request_deadline_seconds: float = 1800.0
    """A proxied request, streamed or not, must finish within this long of
    arriving: 504 before the response starts, or the stream is ended."""
    decision_policy_fail_open: bool = False
    """When a policy with gates cannot be decided (no provider, an error, a
    timeout), let the request through unchecked instead of refusing it with
    503. A policy with only a tier always goes on with the requested model."""
    decision_max_questions: int = 8
    """Most questions in one decision request; each is a backend call."""
    decision_max_state_chars: int = 32_000
    """Longest state of a decision request, in characters. Every question
    sends the whole state again."""
    decision_max_concurrency: int = 4
    """Questions of one decision request asked of the backend at once."""
    # Spend caps: output tokens assumed for a priced cloud request that sets no
    # max_tokens. The estimate is held against the key's cap while the request
    # runs, and charged when the response reports no usage.
    spend_estimate_completion_tokens: int = 4096
    # Prometheus metrics at GET /metrics on the dashboard port. Scrapers send
    # ``Authorization: Bearer <metrics_token>``; without a token the endpoint
    # needs a dashboard sign-in like the rest of the dashboard.
    metrics_enabled: bool = True
    metrics_token: str = ""
    # The Ollama registry cache is gone, but Ollama keeps models pulled through
    # it as ``host:port/library/name``. These still say which prefix to hide.
    cache_port: int = 9200
    cache_external_host: str = ""
    sentry_dsn: str = ""
    sentry_environment: str = "production"
    sentry_traces_sample_rate: float = 0.0
    sentry_profiles_sample_rate: float = 0.0
    sentry_send_default_pii: bool = False
    # Hub: accept outbound worker connections on the Ollama API port at /worker/ws.
    worker_hub_enabled: bool = True
    # Worker: dial out to this hub (https://, wss://, or bare host). Set together
    # with worker_token to pin the link; otherwise it is configured in the dashboard.
    worker_hub_url: str = ""
    worker_token: str = ""
    # Local upstreams the worker relays jobs to. Empty means this router's own
    # Ollama / llama.cpp API ports on 127.0.0.1; "none" disables that protocol.
    worker_ollama_url: str = ""
    worker_llamacpp_url: str = ""
    # Sent as API-KEY to the local upstream when it requires one.
    worker_upstream_api_key: str = ""
    worker_max_concurrency: int = 4
    # Worker: request bodies buffered at once across all jobs from the hub.
    # Jobs whose bodies would go over it are refused with 503.
    worker_max_body_bytes_in_flight: int = 256 * 1024 * 1024
    # Hub: response bytes held per job waiting for the client to read them.
    # A job whose client falls this far behind is failed (and cancelled on
    # the worker) so it cannot stall the other jobs sharing the socket.
    worker_response_buffer_bytes: int = 16 * 1024 * 1024
    # Hub: largest response one job may send back from a worker.
    worker_max_response_bytes: int = 1024 * 1024 * 1024
    # Hub: providers one worker may share individually.
    worker_max_shared_providers: int = 256
    # Hub: provider lists from one worker are applied at most this often.
    worker_catalog_min_interval_seconds: float = 5.0
    # Hub: providers a worker stopped sharing are deleted after this long
    # (0 keeps them until removed by hand).
    worker_unshared_purge_hours: float = 24.0
    # Allow the hub to pull and delete models on this worker.
    worker_allow_admin: bool = False
    # How the hub sees this worker's providers: "combined" (one provider) or
    # "individual" (each shared provider on its own). Empty: the dashboard's
    # choice, combined until set.
    worker_expose: str = ""
    # Where Hugging Face downloads are stored. Mount the same directory into a
    # llama.cpp server's --models-dir to share models without pushing them.
    hf_models_dir: str = "./hf_models"
    # Hugging Face archive: an HF_ENDPOINT that keeps every model downloaded
    # through it for good. It has no sign-in, so it listens on loopback until
    # opened to a trusted network.
    hf_archive_enabled: bool = True
    hf_archive_dir: str = "./hf_archive"
    hf_archive_host: str = "127.0.0.1"
    hf_archive_port: int = 9210
    # Where models come from. Empty: HF_ENDPOINT, else https://huggingface.co.
    hf_archive_upstream: str = ""
    # Used for clients that send no token of their own. Everyone who can reach
    # the archive can then download whatever this token can.
    hf_archive_token: str = ""
    # How long to rely on the last answer about what a branch points at.
    hf_archive_revalidate_seconds: float = 60.0
    # Files that would leave less than this free are passed on, not archived.
    hf_archive_min_free_bytes: int = 10 * 1024**3
    # If set, signs dashboard session cookies; otherwise persisted in app_settings.
    # At least MIN_SESSION_SECRET_LENGTH characters.
    session_secret: str = ""
    # The secret used before session_secret was changed. Only read: values
    # stored under it are re-encrypted or re-hashed with the new one.
    session_secret_previous: str = ""
    # Without session_secret, a random secret is generated and kept in this
    # file (mode 0600) to encrypt provider keys and pepper client key hashes.
    # Empty: secret.key in the directory holding database_path.
    secret_key_path: str = ""
    # External base URL of the dashboard, for links in emails. Empty uses
    # oidc_redirect_base_url, else dashboard_webauthn_origin, else no links.
    dashboard_url: str = ""
    # Always mark session cookies Secure (sent over TLS only). Without it they
    # are Secure whenever the request came over HTTPS, directly or through a
    # proxy that sets X-Forwarded-Proto: https.
    dashboard_cookie_secure: bool = False
    # Fixed external origin for WebAuthn; never derive it from proxy headers.
    dashboard_webauthn_origin: str = ""
    dashboard_require_second_factor: bool = False
    # Comma-separated extra origins (https://llm.example.org) allowed to send
    # state-changing requests to the dashboard. Needed only behind a plain
    # HTTP proxy that rewrites Host without setting X-Forwarded-Host; the
    # OIDC redirect base URL is always trusted.
    dashboard_trusted_origins: str = ""
    # The first dashboard administrator, created at startup when there are no
    # dashboard accounts yet; ignored once any account exists. There is no way
    # to create the first account from the web.
    admin_username: str = ""
    admin_password: str = ""
    # Most API keys one dashboard user may issue themselves on /my-keys
    # (0: no limit). Keys an admin issues on the API Keys tab don't count.
    max_api_keys_per_user: int = 20
    # Most private model groups one dashboard user may define on /my-groups
    # (0: no limit). Each adds candidate lists to the routing table.
    max_model_groups_per_user: int = 20
    # Most workers one dashboard user may register on /my-workers (0: no
    # limit). Workers an admin adds on the Workers tab don't count.
    max_workers_per_user: int = 5
    # Most model pins a dashboard user may set on one of their own keys on
    # /my-keys (0: no limit). Every pin on the key counts, an admin's too;
    # changing an existing pin is always allowed.
    max_pins_per_key: int = 50
    # Days a key a user issues themselves may live (0: no limit); it must
    # expire within this. Admins may still issue keys that never expire.
    max_key_lifetime_days: int = 0
    # Days a renewal adds from now (0: max_key_lifetime_days, or 90 when
    # that is 0 too).
    key_renewal_days: int = 0
    # Put an admin hold on the keys of single sign-on users who have not
    # signed in for this many days (0: never). Checked hourly.
    oidc_key_max_idle_days: int = 0
    # Most chat conversations one dashboard user may keep (0: no limit).
    max_chat_conversations_per_user: int = 500
    # OpenID Connect sign-in for the dashboard. An empty issuer turns it off.
    oidc_issuer: str = ""
    oidc_client_id: str = ""
    oidc_client_secret: str = ""
    oidc_scopes: str = "openid profile email groups"
    # Claim holding the user's groups; dotted paths reach nested claims
    # (Keycloak: realm_access.roles).
    oidc_groups_claim: str = "groups"
    # Members of this group are dashboard administrators.
    oidc_admin_group: str = ""
    # If set, only members of this group may sign in at all.
    oidc_allowed_group: str = ""
    # New single sign-on accounts wait for an administrator to approve them
    # on the Users page before they can use the dashboard.
    oidc_require_approval: bool = False
    # External base URL of the dashboard, e.g. https://llm.example.org. The
    # callback is {base}/login/oidc/callback. Empty uses the request's host.
    oidc_redirect_base_url: str = ""
    # Button label: "Sign in with {name}".
    oidc_display_name: str = "single sign-on"
    # Hide the password form and refuse password sign-in.
    oidc_only: bool = False
    # Also end the session at the identity provider on logout.
    oidc_logout_at_idp: bool = False
    # Permit an http:// issuer (local development only).
    oidc_allow_insecure: bool = False

    model_config = {"env_prefix": "LLAMA_ROUTER_"}

    @model_validator(mode="after")
    def validate_session_secret(self) -> Settings:
        secret = self.session_secret.strip()
        if secret and len(secret) < MIN_SESSION_SECRET_LENGTH:
            raise ValueError(
                f"LLAMA_ROUTER_SESSION_SECRET must be at least "
                f"{MIN_SESSION_SECRET_LENGTH} characters (generate one with "
                f"`openssl rand -base64 48`); to replace a short one, set the old "
                f"value as LLAMA_ROUTER_SESSION_SECRET_PREVIOUS"
            )
        return self

    @model_validator(mode="after")
    def validate_smtp(self) -> Settings:
        if self.smtp_host and "@" not in parseaddr(self.smtp_from)[1]:
            raise ValueError(
                "LLAMA_ROUTER_SMTP_HOST requires LLAMA_ROUTER_SMTP_FROM, "
                "the address emails are sent from"
            )
        return self

    @model_validator(mode="after")
    def validate_webauthn(self) -> Settings:
        origin = self.dashboard_webauthn_origin
        if self.dashboard_require_second_factor and not origin:
            raise ValueError(
                "LLAMA_ROUTER_DASHBOARD_REQUIRE_SECOND_FACTOR requires "
                "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN"
            )
        if origin:
            try:
                parsed = urlsplit(origin)
            except ValueError as exc:
                raise ValueError(
                    "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN is invalid"
                ) from exc
            valid = parsed.scheme == "https" or (
                parsed.scheme == "http" and parsed.hostname == "localhost"
            )
            if (
                not valid
                or not parsed.hostname
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
            ):
                raise ValueError(
                    "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN must be an HTTPS "
                    "origin without a path (http://localhost allowed for development)"
                )
            try:
                ipaddress.ip_address(parsed.hostname)
            except ValueError:
                pass
            else:
                raise ValueError(
                    "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN requires a hostname, "
                    "not an IP address"
                )
            try:
                port = parsed.port
            except ValueError as exc:
                raise ValueError(
                    "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN has an invalid port"
                ) from exc
            hostname = parsed.hostname.encode("idna").decode("ascii")
            if not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in hostname.split(".")
            ):
                raise ValueError(
                    "LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN has an invalid hostname"
                )
            default_port = 443 if parsed.scheme == "https" else 80
            suffix = f":{port}" if port is not None and port != default_port else ""
            self.dashboard_webauthn_origin = f"{parsed.scheme}://{hostname}{suffix}"
        return self

    def effective_database_url(self) -> str:
        """URL used by the app's async SQLAlchemy engine."""
        u = (self.database_url or "").strip()
        if u:
            return u
        path = Path(self.database_path).expanduser().resolve()
        return URL.create("sqlite+aiosqlite", database=str(path)).render_as_string(
            hide_password=False
        )

    def sync_database_url_for_alembic(self, async_url: str | None = None) -> str:
        """Synchronous driver URL for Alembic (no nested asyncio)."""
        u = make_url(async_url or self.effective_database_url())
        dn = u.drivername
        if dn == "sqlite+aiosqlite":
            u = u.set(drivername="sqlite")
        elif dn == "postgresql+asyncpg":
            u = u.set(drivername="postgresql+psycopg")
        elif dn in ("mysql+asyncmy", "mysql+aiomysql") or dn.startswith("mariadb+"):
            u = u.set(drivername="mysql+pymysql")
        # str(URL) masks the password as "***", which Alembic would then use
        # to log in.
        return u.render_as_string(hide_password=False)


settings = Settings()
