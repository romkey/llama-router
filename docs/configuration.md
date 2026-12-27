# Configuration

llama-router reads its configuration from environment variables once at
startup (`src/llama_router/config.py`). Every variable is optional. In Docker,
put them in `.env` next to the compose file; [`.env.example`](../.env.example)
lists them all.

Most variables take the prefix `LLAMA_ROUTER_`, which the tables below leave
out: `DASHBOARD_PORT` means `LLAMA_ROUTER_DASHBOARD_PORT`. Booleans accept
`true`/`false` (also `1`/`0`, `yes`/`no`). Settings saved from the dashboard
(auto-benchmark, worker link) override the environment where noted.

## Database

| Variable | Default | Meaning |
|----------|---------|---------|
| `DATABASE_PATH` | `llama_router.db` (Docker: `/app/data/llama_router.db`) | SQLite file used when `DATABASE_URL` is empty |
| `DATABASE_URL` | *(empty)* | Async SQLAlchemy URL: `sqlite+aiosqlite:///…`, `postgresql+asyncpg://…` or `mysql+asyncmy://…`. Overrides `DATABASE_PATH`. The Docker image includes the PostgreSQL and MySQL drivers; a pip or uv install needs the `postgres` or `mysql` extra; Alembic migrations use the matching sync drivers (`psycopg`, `pymysql`) automatically |

SQLite is the default and fits a single router. To move to PostgreSQL, see
"Migrating data from SQLite to PostgreSQL" in the README.

## Servers

| Variable | Default | Meaning |
|----------|---------|---------|
| `DASHBOARD_HOST` | `0.0.0.0` | Dashboard bind address |
| `DASHBOARD_PORT` | `80` | Dashboard port. Also serves `GET /healthz` (liveness) and `GET /health` (provider summary) |
| `API_HOST` | `0.0.0.0` | Ollama API bind address |
| `API_PORT` | `11434` | Ollama API port; also accepts worker links at `/worker/ws` |
| `LLAMACPP_HOST` | `0.0.0.0` | OpenAI-compatible API bind address (the name predates other backends) |
| `LLAMACPP_PORT` | `8080` | OpenAI-compatible API port |
| `METRICS_ENABLED` | `true` | Serve Prometheus metrics at `GET /metrics` on the dashboard port; see [metrics.md](metrics.md) |
| `METRICS_TOKEN` | *(empty)* | Bearer token scrapers send to `/metrics`. Empty: the endpoint needs a dashboard sign-in, like the rest of the dashboard |
| `API_ON_DASHBOARD_PORT` | `false` | Also serve the Ollama API, the OpenAI API (reranking and Anthropic Messages included), decisions and worker links on the dashboard port. The API ports keep listening either way. Require API keys before exposing it |

## Dashboard sign-in

| Variable | Default | Meaning |
|----------|---------|---------|
| `SESSION_SECRET` | *(empty)* | Secret for signing session cookies, encrypting stored provider keys and the worker hub token, and peppering client API key hashes; each use gets its own key derived with HKDF. At least 32 characters (`openssl rand -base64 48`); the router refuses to start with a shorter one. Empty: cookies use a random secret kept in the database; the rest use a random secret kept in `SECRET_KEY_PATH` |
| `SESSION_SECRET_PREVIOUS` | *(empty)* | The old `SESSION_SECRET` while changing it. Only read: provider keys, the worker hub token and client API keys stored under it are moved to the new secret (provider keys at startup, client keys on first use). Remove it once every client key has been used. Sessions signed with the old secret end |
| `SECRET_KEY_PATH` | *(empty)* | File holding the generated secret when `SESSION_SECRET` is empty, created with mode 0600 and never stored in the database. Empty: `secret.key` beside the SQLite database (`/app/data/secret.key` in the Docker image). Back it up with the database: without it stored provider keys must be entered again and client API keys reissued |
| `DASHBOARD_COOKIE_SECURE` | `false` | Always send session cookies over HTTPS only. Without it they are Secure whenever the request came over HTTPS or with `X-Forwarded-Proto: https` |
| `DASHBOARD_TRUSTED_ORIGINS` | *(empty)* | Comma-separated extra origins (`https://llm.example.org`) allowed to POST to the dashboard. The dashboard refuses state-changing requests whose `Sec-Fetch-Site` or `Origin` says they come from another site; needed only behind a plain-HTTP proxy that rewrites `Host` without setting `X-Forwarded-Host`. `OIDC_REDIRECT_BASE_URL` is always trusted |
| `ADMIN_USERNAME` | *(empty)* | First dashboard administrator, created at startup while there are no dashboard accounts; ignored afterwards. The first account cannot be created from the web |
| `ADMIN_PASSWORD` | *(empty)* | That administrator's password, at least 8 characters |
| `MAX_API_KEYS_PER_USER` | `20` | Most API keys one user may issue themselves on My API keys (0: no limit). Keys an admin issues don't count |
| `MAX_MODEL_GROUPS_PER_USER` | `20` | Most private model groups one user may define on My model groups (0: no limit). Each group has at most 50 members |
| `MAX_WORKERS_PER_USER` | `5` | Most workers one user may register on My workers (0: no limit). Workers an administrator adds on the Workers tab don't count |
| `MAX_KEY_LIFETIME_DAYS` | `0` | Days an API key a user issues themselves may live: it must expire within this when issued, edited or renewed (0: no limit). Admins may issue keys that never expire. An expired key gets 401 "API key expired" and is kept |
| `KEY_RENEWAL_DAYS` | `0` | Days a renewal gives a key from now, not added to what is left (0: `MAX_KEY_LIFETIME_DAYS`, or 90 when that is 0). Whether owners may renew is a dashboard option (Users tab) |
| `OIDC_KEY_MAX_IDLE_DAYS` | `0` | Hold (pause, admin to lift) the API keys of single sign-on users who have not signed in for this many days, checked hourly (0: off) |
| `MAX_PINS_PER_KEY` | `50` | Most model pins a user may set on one of their own keys on My API keys (0: no limit). A pin's model must be one the key may use, and its provider inside the key's locality. Every pin on the key counts, an admin's too; changing an existing pin is always allowed |
| `MAX_CHAT_CONVERSATIONS_PER_USER` | `500` | Most chat conversations one user may keep; past it they must delete one to start another (0: no limit) |
| `DASHBOARD_WEBAUTHN_ORIGIN` | *(empty)* | Fixed external origin, e.g. `https://llm.example.org`, without a path or trailing slash. Enables WebAuthn enrollment. Must use a hostname and HTTPS; `http://localhost:PORT` is allowed for development. The hostname becomes the relying party ID; changing it requires re-enrollment |
| `DASHBOARD_REQUIRE_SECOND_FACTOR` | `false` | Require a second factor for every local dashboard user, including admins. Requires `DASHBOARD_WEBAUTHN_ORIGIN`. Users without an authenticator must enroll after entering their password, before dashboard access. Existing password-only sessions must sign in again. SSO accounts are exempt |
| `OIDC_ISSUER` | *(empty)* | OpenID Connect issuer URL. Empty turns single sign-on off |
| `OIDC_CLIENT_ID` | *(empty)* | Client ID |
| `OIDC_CLIENT_SECRET` | *(empty)* | Client secret |
| `OIDC_SCOPES` | `openid profile email groups` | Requested scopes |
| `OIDC_GROUPS_CLAIM` | `groups` | Claim holding the user's groups; dots reach nested claims (Keycloak: `realm_access.roles`) |
| `OIDC_ADMIN_GROUP` | *(empty)* | Members are dashboard administrators |
| `OIDC_ALLOWED_GROUP` | *(empty)* | If set, only members (and admins) may sign in |
| `OIDC_REQUIRE_APPROVAL` | `false` | New SSO accounts wait for an administrator's approval on the Users page |
| `OIDC_REDIRECT_BASE_URL` | *(empty)* | External dashboard URL, e.g. `https://llm.example.org`; the callback is `{base}/login/oidc/callback`. Empty uses the request's host and `X-Forwarded-*` headers |
| `OIDC_DISPLAY_NAME` | `single sign-on` | Button text: "Sign in with …" |
| `OIDC_ONLY` | `false` | Hide the password form and refuse password sign-in. Ignored without `OIDC_ADMIN_GROUP` |
| `OIDC_LOGOUT_AT_IDP` | `false` | Also end the session at the identity provider on logout |
| `OIDC_ALLOW_INSECURE` | `false` | Allow an `http://` issuer, for local testing only |

## Providers and routing

| Variable | Default | Meaning |
|----------|---------|---------|
| `HEALTH_CHECK_INTERVAL_SECONDS` | `30` | Seconds between provider health checks |
| `QUIET_HEALTH_CHECKS` | `false` | Leave successful `GET /healthz` and `GET /health` requests out of the access log. Failed ones are still logged |
| `TRUSTED_PROXIES` | (empty) | Reverse proxies whose `X-Forwarded-For` header is believed, as IPs or CIDRs separated by commas (e.g. `127.0.0.1,10.0.0.0/8`). Empty ignores the header: the TCP peer is the client in the request log and for anonymous session affinity |
| `REQUEST_LOG_RETENTION_DAYS` | `30` | Delete request log rows older than this, checked hourly; `0` keeps them forever |
| `ALERT_WEBHOOK_URL` | *(empty)* | Webhook alerts: a JSON POST `{event, time, text, details}` to this URL when something needs attention; empty turns them off. Never request content or secrets. Delivered in the background (5 s timeout, 3 tries), at most once per 10 minutes per event and subject; failures are logged, never passed to requests. "Send test alert" on the Users tab |
| `ALERT_EVENTS` | `all` | Which alerts, comma-separated: `provider_offline`, `provider_online`, `model_unavailable`, `worker_disconnected`, `worker_token_expiring` (7 days ahead), `quota_reached` (once a day per user or key and limit), `key_expiring` (7 days ahead), `renewal_requested`, `keys_held` (by the router itself), `event_loop_lag` (p99 over 50 ms between checks every 5 minutes) |
| `AUDIT_RETENTION_DAYS` | `365` | Delete audit trail entries older than this, with the request log; `0` keeps them forever |
| `CIRCUIT_TIMEOUT_MAX_TOKENS` | `4096` | A read timeout on a request asking for more output tokens than this (`max_tokens`, `num_predict`...) is blamed on the request and does not count toward the provider's circuit breaker |
| `AUTO_PROBE_ENABLED` | `true` | Probe a provider's endpoints on add, edit, address change and recovery. Probes never run inference |
| `PROBE_MAX_AGE_HOURS` | `24` | Probe again when the last probe is older than this; `0` turns periodic re-probing off |
| `OLLAMA_API_TRANSLATION` | `true` | Serve Ollama API requests from OpenAI-compatible providers too, translating both ways |
| `SESSION_AFFINITY_ENABLED` | `true` | Keep each conversation on one provider. An API key can override this |
| `SESSION_AFFINITY_TTL_SECONDS` | `1800` | A session forgets its provider after this long without a request |
| `SESSION_AFFINITY_MAX_SESSIONS` | `10000` | Most sessions remembered at once; the least recently used are dropped first |
| `SPEND_ESTIMATE_COMPLETION_TOKENS` | `4096` | Output tokens assumed for a request that sets no `max_tokens`. On a key with a daily spend cap, the estimated cost is held against the cap while the request runs; a response that reports no usage is charged the estimate. Under a daily token limit (Users tab, or per key) the estimated tokens are held the same way |
| `SESSION_AFFINITY_MAX_SESSIONS_PER_KEY` | `200` | Most sessions one API key (or one client address, for requests without a key) may hold; its least recently used go first |
| `SESSION_AFFINITY_CACHE_AWARE` | `true` | Move a session off its provider when the extra wait in that provider's queue would cost more than the next choice re-reading the conversation's prompt (estimated prompt tokens over that provider's measured prompt speed, 500 tokens/s until measured; nothing for a cloud provider's cache). `false` keeps a session on its provider whatever the queue |
| `DECISION_POLICY_TIMEOUT_SECONDS` | `3.0` | Longest an API key's decision policy may take. After that a policy with gates refuses the request (503); a tier-only policy routes it as asked |
| `DECISION_POLICY_FAIL_OPEN` | `false` | When a policy with gates cannot be decided (no provider, error, timeout), let the request through unchecked instead of refusing it |
| `DECISION_MAX_QUESTIONS` | `8` | Most questions in one decision request (each is one backend call); a policy may have one gate fewer |
| `DECISION_MAX_STATE_CHARS` | `32000` | Longest decision request state, in characters |
| `DECISION_MAX_CONCURRENCY` | `4` | Questions of one decision request asked of the backend at once |

## Email digests

The router records providers and models that are added, removed or renamed,
checking every 5 minutes, and shows them a day or a week at a time on the
dashboard's **Changes** page. Each user can also have them emailed daily or
weekly (or never, the default) from their **Account** page. Emails need an
SMTP server:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SMTP_HOST` | *(empty)* | Mail server; empty turns email off |
| `SMTP_PORT` | `587` | Its port |
| `SMTP_SECURITY` | `starttls` | `starttls` (usually port 587), `tls` (usually 465) or `none`. With `none`, the password and emails cross the network unencrypted |
| `SMTP_USERNAME`, `SMTP_PASSWORD` | *(empty)* | Credentials; no username: no sign-in |
| `SMTP_FROM` | *(empty)* | Sender, `address` or `Name <address>`. Required with `SMTP_HOST` |
| `DASHBOARD_URL` | *(empty)* | External dashboard URL for links in emails, e.g. `https://llm.example.org`. Empty uses `OIDC_REDIRECT_BASE_URL`, else `DASHBOARD_WEBAUTHN_ORIGIN`, else no links |
| `DIGEST_HOUR` | `8` | Hour of the day (0 to 23, in the server's time zone, `TZ`) from which digests go out |
| `CATALOG_CHANGES_RETENTION_DAYS` | `365` | Delete recorded changes older than this; `0` keeps them forever |

- A daily digest covers up to the end of the day before; a weekly one is sent
  on Monday and covers up to Sunday. Nothing changed: no email.
- A digest starts where the user's last one ended, so one missed while the
  router or mail server was down is made up by the next. A failed email is
  logged and tried again after an hour.
- A provider going offline is not listed: it keeps its models. Use the
  `provider_offline` alert for that.
- The first check after installing or upgrading only notes what is there.
- Single sign-on accounts use the address from the identity provider unless
  the user enters another.

## Request limits

Limits on what one client can make the router do. For sizes and counts, `0`
turns the limit off.

| Variable | Default | Meaning |
|----------|---------|---------|
| `MAX_BODY_BYTES` | `10485760` (10 MiB) | Largest request body on the API and dashboard ports. A larger one gets 413, whether declared in `Content-Length` or sent chunked |
| `MAX_MEDIA_BODY_BYTES` | `52428800` (50 MiB) | The same for `/v1/audio/` and `/v1/images/` |
| `MAX_N` | `4` | `n` and `best_of` on chat and completion requests are lowered to this |
| `MAX_TOKENS_CAP` | `32768` | `max_tokens`, `max_completion_tokens`, `max_output_tokens` and Ollama's `options.num_predict` are lowered to this (a negative, unlimited `num_predict` too). Absent fields are left absent |
| `UPSTREAM_MAX_CONCURRENCY` | `256` | Upstream calls in flight at once across all clients |
| `UPSTREAM_MAX_CONCURRENCY_PER_KEY` | `32` | Upstream calls in flight at once for one API key. Requests without a key share only the global limit |
| `UPSTREAM_QUEUE_TIMEOUT_SECONDS` | `30` | When those are full, or every provider that can serve it is at its "Max concurrent requests" (set per provider in the dashboard), a request waits this long (never past its deadline) for a slot, then gets 429 with `Retry-After` |
| `MAX_STREAMS_PER_KEY` | `16` | Streamed responses open at once for one API key; one more gets 429 straight away |
| `UPSTREAM_FAILOVER_ATTEMPTS` | `2` | Other providers one request may try when its provider fails before anything reached the client: a connection error, a timeout, or HTTP 401, 403, 404, 408, 429, 500, 502, 503 or 504. Never after the first streamed chunk, after other 4xx answers, after a read timeout on an unstreamed request for more than `CIRCUIT_TIMEOUT_MAX_TOKENS`, for a strict-pinned model, or for a hub request for one provider. Every attempt is routed and checked again (model access, locality, spend cap, hub scope), within one upstream slot and the request deadline. `0` turns failover off |
| `STALL_SECONDS` | `60` | New requests avoid a provider's model once a streamed request to it has waited this long in silence, or three times its usual wait if that is longer. The waiting request is left alone. `0` waits for the request to fail |
| `RECOVERY_PROBE_ENABLED` | `true` | Check models that failed on local providers with one token of inference (or one embedding) until they work again. Cloud providers are never checked this way. `false` lets a live request try instead |
| `REQUEST_DEADLINE_SECONDS` | `1800` | A proxied request must finish this long after it arrives. Before the response starts it gets 504; a stream already under way is ended |

## Benchmarks

The dashboard's **Auto-benchmark** card overrides the `AUTO_BENCHMARK_*`
values once saved.

| Variable | Default | Meaning |
|----------|---------|---------|
| `BENCHMARK_PROMPT` | `Write a short sentence about the weather.` | Prompt used for benchmarks |
| `AUTO_BENCHMARK_ENABLED` | `true` | Benchmark models automatically while their provider is idle |
| `AUTO_BENCHMARK_IDLE_SECONDS` | `300` | How long a provider must go without a request before it is benchmarked |
| `AUTO_BENCHMARK_MAX_AGE_DAYS` | `7` | Benchmarks older than this are run again |
| `AUTO_BENCHMARK_CHECK_SECONDS` | `60` | How often to look for idle providers with work |
| `AUTO_BENCHMARK_CONCURRENCY` | `1` | Providers benchmarked at once; each runs one benchmark at a time |

## Hugging Face archive

See [Hugging Face archive](../README.md#hugging-face-archive) in the README.

| Variable | Default | Meaning |
|----------|---------|---------|
| `HF_ARCHIVE_ENABLED` | `true` | Run the archive |
| `HF_ARCHIVE_DIR` | `./hf_archive` (Docker: `/app/data/hf_archive`) | Where models are kept |
| `HF_ARCHIVE_HOST` | `127.0.0.1` | Bind address. The archive has no sign-in: set `0.0.0.0` only on a trusted network |
| `HF_ARCHIVE_PORT` | `9210` | Port |
| `HF_ARCHIVE_UPSTREAM` | *(empty)* | Where models come from. Empty: the router's `HF_ENDPOINT`, else `https://huggingface.co` |
| `HF_ARCHIVE_TOKEN` | *(empty)* | Hugging Face token for clients that send none. **Everyone who can reach the archive can then download whatever this token can.** The router's own `HF_TOKEN` is not used for this, only for the router's own downloads and whole models archived from the dashboard |
| `HF_ARCHIVE_REVALIDATE_SECONDS` | `60` | How long an answer about which commit a branch points at is relied on |
| `HF_ARCHIVE_MIN_FREE_BYTES` | `10737418240` | Free space to leave on the disk. A file that would leave less is passed on without being archived; nothing is ever deleted to make room |

## Former Ollama registry cache

The cache was removed. Ollama still stores models pulled through it as
`host:port/library/name`; these say which prefix to hide. Leave them unset if
you never used the cache. The other `CACHE_*` variables are ignored.

| Variable | Default | Meaning |
|----------|---------|---------|
| `CACHE_EXTERNAL_HOST` | *(empty)* | Host or IP Ollama backends used to reach the cache. `127.0.0.1` is always recognised |
| `CACHE_PORT` | `9200` | Port the cache used |

## Hub and worker links

See [workers.md](workers.md). Setting `WORKER_HUB_URL` and `WORKER_TOKEN`
together pins the link and locks the dashboard form.

| Variable | Default | Meaning |
|----------|---------|---------|
| `WORKER_HUB_ENABLED` | `true` | Accept worker connections at `/worker/ws` on the Ollama API port |
| `WORKER_HUB_URL` | *(empty)* | Hub to connect to as a worker (`https://`, `wss://` or a bare host) |
| `WORKER_TOKEN` | *(empty)* | Worker token issued by the hub's Workers tab |
| `WORKER_OLLAMA_URL` | *(this router)* | Ollama API the worker relays jobs to; `none` disables Ollama jobs |
| `WORKER_LLAMACPP_URL` | *(this router)* | OpenAI-style API the worker relays jobs to; `none` disables those jobs |
| `WORKER_UPSTREAM_API_KEY` | *(empty)* | `API-KEY` the worker sends to its upstream when that requires one. Not needed for the default upstreams (this router's own ports): the worker proves to them with a per-process token that it relayed the job |
| `WORKER_MAX_CONCURRENCY` | `4` | Jobs the worker runs at once; the hub queues the rest. The worker refuses (503) new jobs while more than four times this many are pending |
| `WORKER_MAX_BODY_BYTES_IN_FLIGHT` | `268435456` (256 MiB) | Request bodies the worker buffers at once across all jobs; a job that would go over is refused with 503 |
| `WORKER_ALLOW_ADMIN` | `false` | Let the hub pull and delete models on this worker |
| `WORKER_EXPOSE` | *(dashboard; `combined`)* | `combined`: the hub sees this worker as one provider. `individual`: each shared provider on its own |
| `WORKER_RESPONSE_BUFFER_BYTES` | `16777216` (16 MiB) | Hub: response bytes held per job for a slow client. A job whose client falls this far behind is failed and cancelled on the worker; other jobs on the same worker are unaffected |
| `WORKER_MAX_RESPONSE_BYTES` | `1073741824` (1 GiB) | Hub: largest response one job may send back; a larger one is cut off with an error |
| `WORKER_MAX_SHARED_PROVIDERS` | `256` | Hub: providers one worker may share individually, counting ones it stopped sharing that are not yet deleted |
| `WORKER_CATALOG_MIN_INTERVAL_SECONDS` | `5` | Hub: a worker's provider list is applied at most this often; only the latest list in between is used |
| `WORKER_UNSHARED_PURGE_HOURS` | `24` | Hub: providers a worker stopped sharing are deleted after this long; `0` keeps them |

## Cloud providers

At startup the router creates a provider for each preset whose key is set, or
updates the key of the one it created before.

| Variable | Meaning |
|----------|---------|
| `PROVIDER_<ID>_API_KEY` | API key for a preset. `<ID>` is one of `OPENAI`, `OPENROUTER`, `ANTHROPIC`, `PERPLEXITY`, `GROQ`, `TOGETHER`, `FIREWORKS`, `DEEPSEEK`, `MISTRAL`, `GEMINI`, `XAI`, `CEREBRAS`, `DEEPINFRA`, `OLLAMA_CLOUD`, `AZURE_OPENAI`, `TYPESAFE` |
| `PROVIDER_AZURE_OPENAI_RESOURCE` | Azure OpenAI resource name, required with its key |

## Hugging Face downloads

| Variable | Default | Meaning |
|----------|---------|---------|
| `HF_MODELS_DIR` | `./hf_models` (Docker: `/app/data/hf_models`) | Where downloads are saved. Mount it into a llama.cpp server's `--models-dir` to share models |

With the [archive](#hugging-face-archive) on, downloads go through it and this
directory gets hard links to the archived files; keep both on one file system.
Of the variables below, the archive uses the token, `HF_ENDPOINT`, the proxy
variables and `SSL_CERT_FILE`.

The `hf` CLI reads these unprefixed variables itself; the Models tab shows
which are set. In Docker, `HF_HOME` defaults to `/app/data/hf`. Leave unused
ones unset (an empty `HF_ENDPOINT` breaks the client).

`HF_TOKEN`, `HF_ENDPOINT`, `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`,
`HF_DEBUG` (logs requests as curl commands, which can include your token),
`HF_HUB_VERBOSITY`, `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_ETAG_TIMEOUT`,
`HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, `HF_HUB_DISABLE_XET`,
`HF_XET_HIGH_PERFORMANCE`, `HF_HUB_DISABLE_SYMLINKS`, `HTTP_PROXY`,
`HTTPS_PROXY`, `NO_PROXY`, `REQUESTS_CA_BUNDLE`, `SSL_CERT_FILE`, and the
deprecated `HUGGING_FACE_HUB_TOKEN` and `HUGGINGFACE_HUB_CACHE`.

## Sentry

| Variable | Default | Meaning |
|----------|---------|---------|
| `SENTRY_DSN` | *(empty)* | Sentry DSN. Empty disables Sentry |
| `SENTRY_ENVIRONMENT` | `production` | Sentry environment name |
| `SENTRY_TRACES_SAMPLE_RATE` | `0.0` | Performance transaction sampling rate, `0.0` to `1.0` |
| `SENTRY_PROFILES_SAMPLE_RATE` | `0.0` | Profiling sampling rate, `0.0` to `1.0` |
| `SENTRY_SEND_DEFAULT_PII` | `false` | Include user and IP headers where available |

## One router process

llama-router runs as one process with one event loop. Do not add uvicorn
workers or run several routers on one database. Each process keeps its own:

- API key cache (300 s)
- daily spend totals and reservations
- in-flight request counts, which routing ranks on
- session affinity bindings
- per-key concurrency and stream limits
- 429 cooldowns
- dashboard login throttle
- worker hub sockets

With two processes, a key could spend twice its cap, hold twice its
concurrency, and lose its session affinity on every other request. A router
that finds another process's live lease in the database logs an error at
startup and keeps running.

Fairness between clients comes from the per-key limits, not from more
processes. `UPSTREAM_MAX_CONCURRENCY_PER_KEY` caps one key's upstream calls in
flight, and `MAX_STREAMS_PER_KEY` caps its open streams, so one busy key
can't take every slot. JSON bodies over 1 MB are parsed and serialised in a
worker thread, so a large image or document doesn't hold the loop for every
other request.

**When to revisit:** the `llama_router_event_loop_lag_seconds` histogram (see
[metrics.md](metrics.md)) shows how late the loop wakes a task that sleeps a
fixed interval, which is how long any request may wait behind others. Revisit
when its p99 stays above 50 ms, or when the process uses most of one CPU core.
For example:

```promql
histogram_quantile(0.99, rate(llama_router_event_loop_lag_seconds_bucket[5m])) > 0.05
```

The next step then is several router processes behind a proxy that sends each
API key to the same process every time, so each key's limits, spend and
sessions stay in one place.

## Other

| Variable | Default | Meaning |
|----------|---------|---------|
| `TZ` | system | Timezone for dashboard timestamps, e.g. `America/New_York` |
| `APP_VERSION` | `latest` | Image tag `docker-compose.prod.yaml` runs |
| `LLAMA_ROUTER_TEST_DATABASE_URL` | *(empty)* | Tests only: run database tests against this server instead of a temporary SQLite file. Its tables are emptied before every test |
