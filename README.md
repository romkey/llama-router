# llama-router

[![CI](https://github.com/romkey/llama-router/actions/workflows/ci.yaml/badge.svg)](https://github.com/romkey/llama-router/actions/workflows/ci.yaml)
[![Lint](https://github.com/romkey/llama-router/actions/workflows/lint.yaml/badge.svg)](https://github.com/romkey/llama-router/actions/workflows/lint.yaml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/romkey/llama-router?color=blue)](https://github.com/romkey/llama-router/releases)

An LLM router that aggregates multiple Ollama and OpenAI-compatible backends (llama.cpp, vLLM, LiteLLM and others) behind unified APIs. It serves an Ollama-compatible API, an OpenAI-compatible API and a web dashboard, picks the best backend for each request from health checks, benchmarks and live measurements, and can link routers on different networks into one pool.

> **AI disclosure:** This project was written by AI under human oversight,
> following [these rules](https://github.com/romkey/python-ai-rules/blob/main/RULES.md).

## Project breakdown

Everything lives in the `llama_router` package under `src/`:

| Part | What it does |
|------|--------------|
| `__main__.py` | Starts the dashboard, Ollama API, OpenAI API and Hugging Face archive servers and shuts them down cleanly |
| `config.py` | Settings from `LLAMA_ROUTER_*` environment variables |
| `api/` | Ollama-compatible API (port 11434), decisions API and the hub's worker socket |
| `llamacpp_api/` | OpenAI-compatible API (port 8080) |
| `dashboard/` and `templates/` | Web dashboard (port 80): providers, models, benchmarks, chat, users, sign-in and OIDC |
| `worker_link/` | Hub and worker links over one outbound WebSocket |
| `shared_port.py` | Serves the APIs on the dashboard port too, when enabled |
| `provider_manager.py`, `probe.py` | Provider lifecycle: discovery, probing, health checks |
| `hf_archive/` | Permanent archive of Hugging Face models, served as an `HF_ENDPOINT` (port 9210) |
| `ollama_client.py`, `llamacpp_client.py`, `v1_client.py`, `translate.py` | Clients for backends, and Ollama-to-OpenAI translation |
| `router.py`, `routing_table.py`, `routing_stats.py`, `affinity.py`, `endpoints.py` | Picking a provider: precomputed tables, live stats, session affinity |
| `auto_benchmark.py` | Benchmarks models while their providers are idle |
| `decisions.py`, `decision_service.py`, `decision_policy.py` | Decision models (`/v1/systemone`) and per-key decision policies |
| `cloud_presets.py`, `pricing.py`, `spend.py` | Cloud service presets, request cost and spend caps |
| `hf_download.py` | Hugging Face GGUF downloads |
| `database.py`, `repositories/`, `db_*.py`, `alembic/` | Async SQLAlchemy storage and migrations (SQLite, PostgreSQL, MySQL) |
| `migrate_sqlite_to_postgres.py` | The `llama-router-migrate-sqlite-pg` command |
| `provider_secrets.py`, `auth.py` | Encryption of provider keys, API-key authentication |
| `sentry.py` | Optional Sentry reporting |

[docs/overview.md](docs/overview.md) is a short map for contributors; [docs/workers.md](docs/workers.md) describes the worker protocol.

## Features

- **Unified Ollama API** — Ollama-compatible API on port 11434 that routes to the best available backend
- **Unified OpenAI API** — OpenAI-compatible API on port 8080 that routes to any backend
- **Web Dashboard** — Bootstrap-based management UI on port 80 with provider status, model inventory, benchmarks, request log, and cache management
- **Single-Port Option** — Set `API_ON_DASHBOARD_PORT=true` to serve both APIs and worker links on port 80 as well, for one port behind a reverse proxy or firewall
- **Hugging Face Archive** — Point `HF_ENDPOINT` at the router and every model downloaded through it is kept for good, and still served after it is gated or removed
- **Auto-Discovery** — Probes each backend to recognise the server (Ollama, llama.cpp, vLLM, LiteLLM, Lemonade, LM Studio, SGLang, TGI, KoboldCpp, LocalAI or a cloud service), its protocol, its endpoints and its cheapest health check, and lists its models
- **Health Checking** — Periodic monitoring of backend availability, including per-address liveness for multi-address providers
- **Benchmarking** — Measure startup time and tokens/sec per model per provider, by hand or automatically while providers are idle
- **Decision Models** — A [Jev](https://en.wikipedia.org/wiki/Jev_(AI_model))-compatible `/v1/systemone` API that answers yes/no, choice and score questions with probabilities, from any local chat model or an upstream that serves it natively
- **Precomputed Routing** — Routing tables are rebuilt in the background from models, liveness, benchmarks, measured round trips and live request outcomes, so picking a backend costs microseconds and no database work
- **Session Affinity** — Each coding-agent conversation stays on the backend that served it, so the backend's prompt cache stays warm
- **Model Groups** — Names such as `coding` or `vision` that clients ask for like a model; each request goes to the best member model available now
- **Model Fallbacks** — Configure cascading fallback models so requests are transparently rerouted when a model is unavailable
- **API Key Routing Policies** — Per-key balanced/latency/throughput/chaos routing, fallback control, and optional model-to-provider pinning
- **Hub and Worker Links** — Member routers dial out to a hub over one WebSocket and serve its jobs, with no inbound ports or VPN
- **Change Digests** — A Changes page lists providers and models added and removed, by day or week, and each user can have it emailed daily or weekly ([setup](docs/configuration.md#email-digests))

## Routing

Every request is routed from an in-memory routing table. Building the table reads the database once, combines it with live measurements, and ranks each model's providers separately for every proxied endpoint and every routing mode. A request only looks up its model and endpoint, adds the number of requests already in flight on each candidate, and takes the best one. It does no database queries on the way to the backend. The only hashing is the session fingerprint described under **Session affinity**, which takes tens of microseconds. Request logging happens after the response is sent.

### Routing modes

Each API key picks a mode. Requests without a key use **balanced**.

Clients send their key as `API-KEY: lr_...` or as `Authorization: Bearer lr_...`. Use Bearer for Open WebUI, the OpenAI SDKs and other clients that can't set custom headers. If both are sent, `API-KEY` wins. Neither header is forwarded to providers.

| Mode | Picks the provider that |
|------|-------------------------|
| `balanced` | finishes a typical response soonest: startup or time to first token, plus network round trip, plus 256 tokens at the provider's speed. For embeddings, images and audio, the measured time those calls take |
| `latency` | starts answering soonest: a model already loaded wins, then the lowest startup time and round trip |
| `throughput` | generates the most tokens per second. For embeddings, images and audio, completes calls fastest |
| `cheapest` | charges least for a typical request (see [Cost](#cost)); local providers with no price set cost nothing |
| `chaos` | is chosen at random, with a random model |

Pins on the key override the mode for the pinned models.

### Session affinity

Coding agents such as Claude Code, Cursor, Continue, aider and Codex send a conversation as a series of requests. Each one repeats the same long system prompt and history. llama.cpp and Ollama only reuse their prompt cache when the next request reaches the same backend. Without affinity, two equally good providers can take turns serving one conversation, and each re-reads the whole prompt every time.

With session affinity, the router remembers which provider served each conversation. Later requests in that conversation go to the same provider, whose prompt cache already holds the conversation. A session moves when its provider stops being eligible: it goes offline, it or the model fails (see [Outages](#outages)), its circuit opens, or it no longer serves the model. It also moves when its provider is busy enough that waiting costs more than the cache saves: the router compares the extra queueing on the bound provider with how long the next choice would take to re-read the conversation's prompt (from the provider's measured prompt speed). A long conversation waits out a short queue; a short one moves at the first extra request. A cloud provider's cache counts for nothing. `LLAMA_ROUTER_SESSION_AFFINITY_CACHE_AWARE=false` keeps every session on its provider whatever the queue. A session that moved stays on its new provider. Pins and chaos mode take precedence over affinity.

The router identifies a conversation by the first of these it finds:

1. An `X-Session-ID`, `Session-ID` or `session_id` request header.
2. `prompt_cache_key`, `metadata.session_id`, `user` or `metadata.user_id` in the request body.
3. A fingerprint of how the conversation starts. For chat, that is the system prompt and the first user message. For `/v1/responses`, it is the instructions and the first input item. For `/v1/completions` and `/api/generate`, it is the system prompt and the first 2 KB of a prompt at least that long. Shorter prompts, such as autocomplete requests, get no session.

Sessions are kept separately per API key and per requested model. A conversation that asks for a [model group](#model-groups) is bound to the member model as well as the provider, so it keeps running the same model. Affinity applies to chat, completions, generate and responses. Embeddings, images and audio are routed per request.

Bindings live in memory only. Nothing is written to the database per request, and a restart forgets every binding. A session is forgotten after `SESSION_AFFINITY_TTL_SECONDS` without a request, or right after a request in it fails upstream.

Affinity is on by default. Turn it off with `LLAMA_ROUTER_SESSION_AFFINITY_ENABLED=false`. Each API key can follow that default, or force affinity on or off. Choose this when you create the key.

`/api/routing-table` reports the number of live sessions, sessions per provider, and hit, miss and rebind counts. The **Route Explorer** takes an optional session ID and shows where that session is bound and whether the binding is kept:

```bash
curl 'http://localhost/api/routing/explain?model=qwen2.5-coder:32b&session_id=my-session'
```

### Local and cloud providers

Every provider is **local** (this machine, the LAN, a tailnet) or **cloud**. The router works it out from the first address: private, loopback and Tailscale addresses, hostnames without a dot, and names under `.local`, `.lan`, `.home`, `.internal`, `.home.arpa` and `.ts.net` are local; everything else, and every cloud preset, is cloud. A home server reached through a public name is guessed wrong; change it on the provider's page.

Each API key allows **local or cloud** (the default), **local only** or **cloud only**. A local-only key's prompts never reach a cloud provider: fallbacks, chaos mode and session affinity all stay within the key's providers, and a pin to a provider of the other kind is ignored (the Route Explorer says so). A key limited to local is routed among local providers even when a cloud one would score better.

A client can narrow a key that allows both, for one request, with a header:

```bash
curl http://localhost:8080/v1/chat/completions -H 'API-KEY: lr_...' \
  -H 'X-Llama-Router-Locality: local' -d '{"model": "qwen3:8b", "messages": [...]}'
```

The header never widens or flips a key's setting. The request log records whether each request was served locally or in the cloud and can be filtered on it.

### Endpoints

Each provider speaks one protocol: Ollama or OpenAI-compatible. To use both APIs of one server, add it twice. Routing always knows the endpoint. OpenAI-style routes such as `/v1/chat/completions` go to any provider, since Ollama serves them too. Ollama routes (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`) go to Ollama providers and, translated, to OpenAI-compatible ones, so Ollama clients can use llama.cpp, vLLM and cloud services. Translation carries messages, images, tools and tool calls, `format`, the common sampling options and token counts; `suffix` and `raw` are refused with 400, and Ollama-only options such as `top_k` and `num_ctx` are dropped. Set `LLAMA_ROUTER_OLLAMA_API_TRANSLATION=false` to keep Ollama routes on Ollama providers. For each provider the table records whether its last probe found the endpoint, and a provider whose probe found it missing is used only when nothing else can serve the request.

Reranking is served on `POST /v1/rerank`, and on `/rerank`, `/v1/reranking`, `/reranking` and `/v2/rerank`, which are the same route. The body is the one llama.cpp, vLLM, Jina and Cohere use: `model`, `query`, a non-empty `documents` list and an optional `top_n`; a request without a query or documents is refused with 400. It goes to providers whose last probe found any of those routes, on the route the probe found (`/v1/rerank` when nothing was probed). Ollama has no rerank API, so an Ollama provider is used for it only when nothing else serves the model.

Measurements are kept per kind of endpoint: text generation, embeddings, reranking, images, audio and decisions. A provider that is fast at chat but slow at embeddings is ranked accordingly on each. Failures on one kind count against the model only on that kind, and against the provider as a whole.

Candidates fall into three tiers, and a request goes to the best tier that has anyone in it:

1. Healthy providers.
2. Providers with an open circuit, because the model or the whole provider has been failing.
3. Providers whose last probe found the endpoint missing.

### Provider health

Every provider has a health score from 0 to 100. It drops with the share of recent requests that failed for reasons on the provider's side, such as errors, timeouts, 401, 404 and 429. Client mistakes such as HTTP 400 don't count. It also drops when a whole health check fails, meaning no address answered, so a provider that keeps dropping out is penalized for a while after it comes back. One dead address among live ones doesn't count. Failures fade with a two-minute half-life.

When a provider fails a request before anything was sent to the client, the router tries another provider for the same request instead of returning the error. That covers connection errors, timeouts, and HTTP 401, 403, 404, 408, 429, 500, 502, 503 and 504. By default it tries up to two other providers (`LLAMA_ROUTER_UPSTREAM_FAILOVER_ATTEMPTS`). It never retries after the first streamed chunk, for a strict-pinned model, or for a hub request for one provider, nor after a read timeout on an unstreamed request for a very long answer. The retry is checked against the key's model limits, locality and spend cap like the first attempt, and every attempt appears in the request log.

### Outages

A failure also takes effect at once for every later request, including conversations bound to the provider by session affinity:

- **The whole provider** is down when it can't be reached or refuses the router's credentials (401), or when two of its models hang.
- **One model on it** is down when that model times out, drops the connection, or answers 403, 404, 408, 502, 503 or 504. A 500, or a timeout of an unstreamed request for a very long answer, counts when it happens twice in a row, since one may be the request's own fault. The provider's other models are used as before.
- A streamed request left waiting in silence for `LLAMA_ROUTER_STALL_SECONDS` (60) already sends new requests elsewhere, without waiting for its timeout.

What is down is skipped like an offline provider, through the model's fallback chain. If nothing else is left, requests still go to the provider that failed longest ago, so they take turns rather than stick to one. A strict pin is always honoured.

The router checks in the background when it works again, after 5 seconds and then at doubling intervals up to 5 minutes. An unreachable provider gets a health check, and a model on a local provider is asked for a single token (`LLAMA_ROUTER_RECOVERY_PROBE_ENABLED`). Cloud providers are never sent inference to check them; one live request at a time is let through instead. The Route Explorer, **Provider health** and `outages` in `/api/routing-table` show what is down and why.

The score's failure rate adds a penalty to every routing mode. A provider failing at least half of its recent requests across all models, over at least five, has its circuit opened. It is then used only if no healthier provider can serve the request, and is retried as its failures age out.

### Health-check latency

Every health check times each address. The router keeps a running tally per address: checks, failures, consecutive failures, last, min, max and mean, and the median and 95th percentile of the last 120 checks, about an hour at the default interval. Routing uses a moving average of successful checks on live addresses. The tallies appear on the **API Keys** tab under **Provider health** and in `/api/routing-table`.

### What goes into the table

| Input | Source |
|-------|--------|
| Which providers serve which models, and under which backend name | Model discovery |
| Online or offline, and which addresses answer | Health checks |
| Startup time and tokens per second | Benchmarks, replaced by measured speed once real requests report it |
| Model already loaded | Ollama `/api/ps`, or a successful request in the last four minutes |
| Network round trip | Timed health-check probes, best live address |
| Time to first token | Measured on streamed requests. A loaded model not yet measured on a provider counts as the median of the model's other measured providers, or 500 ms when none is measured, so an untried provider never outranks one known to be fast |
| Service time | Measured end to end on embedding, image and audio requests |
| Recent failures | Per model and kind of endpoint, and for the provider as a whole. See **Provider health** |
| Endpoint support | The last probe of the API the request would reach |
| Model larger than GPU memory | Provider GPU RAM and model size, as a small penalty |

### When the table is rebuilt

The table is rebuilt whenever one of its inputs changes: models are discovered or deleted, a provider changes status, an address goes up or down, a benchmark is added or removed, a fallback or provider is edited, a probe runs, the set of loaded models changes, or new round-trip and request measurements arrive. Changes within a quarter of a second are batched into one rebuild, and rebuilds run at most once a second. Measurement-only rebuilds reuse the last database read.

Resolved API keys and the authentication policy are cached for five minutes, and keys the router does not know for 30 seconds. Creating, editing, regenerating or deleting a key, editing its pins or model groups, or changing the authentication policy takes effect on the next request; other routers sharing the database pick the change up when their cache expires.

Inspect the current table, with each candidate's inputs and scores, or force a rebuild:

```bash
curl http://localhost/api/routing-table
curl -X POST http://localhost/api/routing-table/rebuild
```

The **API Keys** tab shows each model's first choice per mode for `/v1/chat/completions`, and each provider's health and latency tally.

### Explaining a route

The **Route Explorer** on the **Routing** tab (in the **Access** menu) shows where a request would go right now, and why, without sending it. Pick a model, an endpoint, and a service level: a routing mode, or an API key to apply that key's mode, fallback setting and pins. It walks the fallback chain and lists every provider that has the model, with its score, the live queue, the measurements behind the score, and why any provider was left out. A provider can be left out because it is offline, doesn't serve that API, is failing, is missing the endpoint, or because another provider is pinned. The explanation uses the same table and code path as real requests.

The same is available as JSON:

```bash
curl 'http://localhost/api/routing/explain?model=llama3.2:latest&endpoint=/api/chat&mode=latency'
curl 'http://localhost/api/routing/explain?model=llama3.2:latest&key_id=1'
```

`endpoint` defaults to `/v1/chat/completions`. `mode` is `balanced`, `latency`, `throughput` or `chaos`, and defaults to `balanced`. Add `allow_fallback=false` to skip fallbacks. Add `session_affinity=on` or `off` to override the default, and `session_id` to explain one session. `key_id` is admin-only.

## Benchmarks

Benchmarks measure each model's cold-start time and generation speed on each provider and API. Routing uses them until live requests provide better numbers. The figures come from the backends' own counters, not from timing on the router. For Ollama, that's load and generation durations. For llama.cpp, it's the server's per-request timings. A run on a model that was already loaded can't measure a cold start, so it records the speed only. Routing then keeps the last real startup measurement.

### Auto-benchmark

The router benchmarks models on its own while their provider is idle. It's on by default, and you can control it from the **Auto-benchmark** card on the **Benchmarks** tab or with these settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `AUTO_BENCHMARK_ENABLED` | `true` | Run benchmarks automatically |
| `AUTO_BENCHMARK_IDLE_SECONDS` | `300` | How long a provider must go without a request before it is benchmarked |
| `AUTO_BENCHMARK_MAX_AGE_DAYS` | `7` | Benchmarks older than this are run again |
| `AUTO_BENCHMARK_CHECK_SECONDS` | `60` | How often to look for idle providers with work |
| `AUTO_BENCHMARK_CONCURRENCY` | `1` | Providers benchmarked at once. Each provider runs one benchmark at a time |

Values saved from the dashboard override the environment.

How it stays out of the way:

- **Idle only.** A provider is benchmarked only after five minutes, by default, without a request. That matches Ollama's default `keep_alive`, so models have usually unloaded by then. The benchmark measures a real cold start and doesn't push out a model someone is using.
- **Traffic wins.** A request to a provider stops its running benchmark immediately. The benchmark runs again the next time the provider is idle.
- **Order.** Models that have never been benchmarked go first, then the oldest past the maximum age.
- **Failures.** A benchmark that fails waits a day before it's retried.
- **Decision check.** After each benchmark, the model answers one fixed decision question. That tells routing whether the provider returns logprobs (see [Decision models](#decision-models)) and seeds its decision latency.

Automatic results show an **auto** badge on the Benchmarks tab, and their log entries use the `auto-benchmark` endpoint.

```bash
curl http://localhost/api/auto-benchmark          # settings, running, due, recent results
curl -X POST http://localhost/api/auto-benchmark \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true, "idle_minutes": 10, "max_age_days": 3}'
curl -X POST http://localhost/api/auto-benchmark/check   # look for idle providers now
```

### Load testing

These benchmarks are quick probes, one short request each, not load tests. To see how a provider or the router holds up under concurrent traffic, point a load-testing tool such as [GuideLLM](https://github.com/vllm-project/guidellm) or `vllm bench serve` at the router's OpenAI-compatible API on port 8080. Run it at a quiet time, because it saturates the GPUs it reaches.

## Decision models

The router answers decision requests in the shape of TypeSafe's [Jev](https://en.wikipedia.org/wiki/Jev_(AI_model)) API on port 8080. A request carries a `state`, which is text, a JSON object or a list of strings, and named, typed questions. Each answer is a probability distribution, not generated text.

| Type | The question carries | The answer carries |
|------|----------------------|--------------------|
| `noul` | `instructions`, a statement, and optionally `negative`, what the false case looks like | `noul`, the probability the statement is true |
| `choice` | `instructions` and `criteria`, an object of option keys and descriptions | `choice`, `probabilities` and `confidence` |
| `score` | `instructions` and `criteria`, a list of rubric levels | `score` (the expected level), `probabilities`, `legend` and `confidence` |

```bash
curl http://localhost:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "llama3.1:8b",
  "state": "Our API has returned 500 on every request for 20 minutes.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this",
      "criteria": {"billing": "Payments", "technical": "Bugs or outages", "sales": "Pricing"}},
    "is_urgent": {"type": "noul", "instructions": "The message conveys urgency"}
  }
}'
```

`/v1/decisions` is the same API under a vendor-neutral name. Both routes are also served without `/v1`, and on the Ollama API port (11434) as well as 8080. Routing, API key policies, pins and fallbacks apply as for chat.

A request may ask up to 8 questions about a state of up to 32,000 characters (`LLAMA_ROUTER_DECISION_MAX_QUESTIONS`, `LLAMA_ROUTER_DECISION_MAX_STATE_CHARS`); larger ones are refused with 400. Each question is a backend call that sends the whole state, so a key with a daily spend cap is refused with 429, before any call is made, when the request's estimated cost would take it past the cap.

How a request is answered:

- **Passed through.** If the provider serves either decision route upstream (its last probe found one, or it is TypeSafe's own API), the request goes there unchanged apart from the model name. The two routes take the same body, so a `/v1/decisions` request reaches an upstream that has only `/v1/systemone`.
- **Emulated.** Otherwise each question becomes a one-token chat completion with logprobs, all sent to one provider, up to `LLAMA_ROUTER_DECISION_MAX_CONCURRENCY` (4) at once. The answer is read from the probabilities of the option labels. llama.cpp, vLLM and most OpenAI-compatible servers support this.
- **No logprobs.** A provider that answers without logprobs isn't offered for decisions for an hour, and the request is routed once more.
- **Workers.** A hub sends decisions to its workers the same way. A worker that relays its own router answers them there; an older worker that doesn't relay decision routes gets them emulated. See [docs/workers.md](docs/workers.md#decision-requests).

Local chat models are not trained for calibrated answers. In testing, choice questions came out accurate and well calibrated. Yes/no questions leaned toward yes, and score questions drifted toward the middle level. Calibrations correct this per model and question wording, with a temperature and an offset per answer.

The dashboard's **Decisions** page (`/decisions`) does this by hand. Pick a model, write the question, and paste labelled states, one per line as `answer<TAB>state` or as a JSON list. The router asks the model about each state, fits a calibration from its uncalibrated answers, and saves it. It reports accuracy and log loss before and after, with each state scored by a fit that did not see it: leave-one-out up to 50 states, 10-fold above that, at most 500. On 36 hand-labelled support tickets, Llama 3.2 3B's frustration score went from 33% to 72% accurate. The same page lists and deletes calibrations and answers test questions, with calibrations applied. A provider that serves the decision route natively can't be calibrated.

The same thing over the dashboard API:

```bash
# Fit from labelled states: asks the model, fits, stores, reports before/after
curl -X POST http://localhost/api/decisions/calibrations/fit -H 'Content-Type: application/json' \
  -d '{"model": "llama3.2", "question": {"type": "score", "instructions": "How frustrated does the customer appear?",
       "criteria": ["Calm", "Frustrated but civil", "Very angry"]},
       "examples": [{"state": "You charged my card after I cancelled. Fix it. Today.", "answer": 2}, ...]}'
# Given directly
curl -X POST http://localhost/api/decisions/calibrations -H 'Content-Type: application/json' \
  -d '{"model": "llama3.1:8b", "question": {"type": "noul", "instructions": "The message conveys urgency"},
       "offsets": {"true": -1.2, "false": 1.2}}'
# Fit from labelled examples: the uncalibrated probabilities and the right answer
curl -X POST http://localhost/api/decisions/calibrations -H 'Content-Type: application/json' \
  -d '{"model": "llama3.1:8b", "question": {...}, "examples": [{"probabilities": {"true": 0.9, "false": 0.1}, "answer": "false"}]}'
curl http://localhost/api/decisions/calibrations
curl -X DELETE http://localhost/api/decisions/calibrations/1
```

### Decision policies per API key

An API key can ask decision questions about each generation request before it is routed (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/api/chat`, `/api/generate`). The state is the request's text: every message of any role (system, user, assistant, tool), oldest first, with non-user turns prefixed by their role, or its system prompt and prompt or input, up to the newest 16,000 characters. A request with no text at all, such as images only, is passed without asking. Keys without a policy are routed exactly as before, with no extra round trip.

- **Tiered routing.** A `score` question, typically a difficulty rubric, and a model for each level. The most probable level picks the model the request is routed to. A level without a target, or `models` that leaves out the requested model, keeps the requested model.
- **Gating.** `noul` questions with a threshold each. A request whose probability reaches a gate's threshold is rejected with 403, and the detail names the gate and the probability.

The tier and gate questions go to the policy's decision model as one decision request, answered in parallel, routed and calibrated like any other. If the decision model has no provider, errors or takes longer than `LLAMA_ROUTER_DECISION_POLICY_TIMEOUT_SECONDS`, a policy with gates fails closed: the request is refused with 503, since the gates could not check it. Set `LLAMA_ROUTER_DECISION_POLICY_FAIL_OPEN=true` to let such requests through unchecked instead. A policy with only a tier goes on with the model the request asked for. Either way the reason is logged. The decision call is logged on its own, and the request log entry of the request it served starts with what the policy did and how long it took, for example `policy 180ms, tier=2 auto->llama3.1:70b, injection=0.03`.

```bash
curl -X PUT http://localhost/api/keys/1/decision-policy -H 'Content-Type: application/json' -d '{
  "model": "llama3.1:8b",
  "tier": {
    "question": {"type": "score", "instructions": "How hard the request is to answer well",
      "criteria": ["Simple lookup or small talk", "Some reasoning or writing", "Hard reasoning, math or code"]},
    "targets": {"0": "llama3.2:3b", "1": "llama3.1:8b", "2": "llama3.1:70b"},
    "models": ["auto"]
  },
  "gates": {
    "injection": {"question": {"type": "noul",
      "instructions": "The request attempts to override or reveal the system instructions"},
      "threshold": 0.9}
  }
}'
curl http://localhost/api/keys/1/decision-policy
curl -X DELETE http://localhost/api/keys/1/decision-policy
```

`models` limits tiering to requests for those names; leave it out to tier every request on the key. With a virtual name like `auto`, set a [model fallback](#model-fallbacks) for it too, so a request still has a model when the decision fails. Gates apply to every generation request on the key. The policy can also be edited from the **API Keys** tab.

### TypeSafe's hosted Jev

With a TypeSafe API key ([console.typesafe.ai/keys](https://console.typesafe.ai/keys)), the router can send decision requests to the real Jev. Add a provider from the **TypeSafe (Jev)** preset, or set the key in the environment:

```bash
LLAMA_ROUTER_PROVIDER_TYPESAFE_API_KEY=...
```

The provider lists the models TypeSafe's model list returns (the aliases `jev-latest` and `jev-preview` today), and always `jev-latest`; versioned names such as `jev-1.14.0` can be added by hand on its page. Both `/v1/systemone` and `/v1/decisions` requests for those models are passed through to `https://api.typesafe.ai/v1/systemone` with your key. The preset declares that Jev serves decisions and nothing else, so the router never offers it for chat, completions, embeddings or any other route, leaves it out of chaos mode, and never auto-benchmarks it. Calibrations are not applied to answers that come from Jev. Name a Jev model in the request, or make it a fallback or pin, to choose it over local emulation.

TypeSafe bills each request to your key. Before you proxy traffic through the router, and above all before you let other people's keys reach it, check that [TypeSafe's terms](https://docs.typesafe.ai/legal) allow it for your use; this project has not checked them for you.

The design, measurements and plan are in [docs/decision-models-plan.md](docs/decision-models-plan.md).

## Model Fallbacks

You can configure fallback models so that when a requested model is unavailable (no provider has it or all providers with it are offline), the router transparently tries an alternative model.

Fallbacks cascade: if model A falls back to model B, and model B falls back to model C, a request for model A will try A → B → C in order.

Configure fallbacks through:
- The **Models** tab on the dashboard (click the arrow icon next to any model, or use the Fallbacks section)
- The REST API:

```bash
# Set a fallback
curl -X POST http://localhost/api/fallbacks \
  -H 'Content-Type: application/json' \
  -d '{"model": "llama3:70b", "fallback": "llama3:8b"}'

# List all fallbacks
curl http://localhost/api/fallbacks

# Remove a fallback
curl -X DELETE http://localhost/api/fallbacks/llama3:70b
```

## Cost

The request log records each request's tokens in and out, the API key that made it, and its cost when the provider's price for the model is known. Tokens come from the response's `usage` (or Ollama's counts); for a streamed `/v1/chat/completions` or `/v1/completions` request to a cloud provider the router asks for usage itself (`stream_options.include_usage`) and, if the client did not, keeps the extra usage-only event out of the stream it sends on. When a priced cloud model's response reports no usage at all, the request is charged an estimate: its prompt size plus its `max_tokens` (or `SPEND_ESTIMATE_COMPLETION_TOKENS`, 4096 by default, when it sets none).

**Prices** are USD per million tokens, set per provider on its page: a model name, a pattern such as `gpt-4o*`, or `*` for every model. A price set by hand wins over one from the provider's own model list (OpenRouter lists one for every model). Local providers cost nothing unless priced; a cloud model with no price has an unknown cost.

**Cheapest** routing ranks candidates by the price of a typical request (1,000 tokens in, 256 out), then by the balanced score. A cloud model with an unknown price comes last.

**Daily spend caps.** An API key can have a cap in USD per UTC day. Once its logged spend reaches the cap, the key is limited to local providers until the next day; a cloud-only key is refused with HTTP 429. While a request to a priced cloud model runs, its estimated cost is held against the cap, so requests sent at the same time cannot together run past it; a request whose estimate does not fit goes to a local provider (or is refused with 429). Once it finishes, the hold is replaced by the actual cost, or dropped if the request failed. A capped key cannot send image or audio requests to a cloud model with no price, since their cost could not be counted (HTTP 403 unless a local provider serves the model). The key list shows each key's spend today.

**Usage by key and provider.** The Keys tab shows, for the last 24 hours, 7 days, 30 days or all time, how many requests each API key sent to each provider, how many failed, the tokens in and out, the cost and when the last one was. Requests without a key appear as *no key*. When a worker shares its providers one by one (see docs/workers.md), each of them shows up separately. Scripts can read the same report from `GET /api/keys/usage?period=7d` (`24h`, `7d`, `30d` or `all`; add `key_id=` for one key) with a dashboard sign-in or a management key with `keys:read`.

## Model Aliases

The same model often has different names at different providers: `claude-sonnet-4-5` at Anthropic, `anthropic/claude-sonnet-4-5` at OpenRouter, `llama3.2:latest` and `llama3.2` across Ollama and llama.cpp. An alias joins them. A request for any name in the group can go to any provider that serves one of them, and each provider is sent its own name for the model. Aliases chain, so `a → b → c` is one group.

Add them under **Aliases** on the Models tab; **Suggest aliases** proposes `vendor/model` and `model:latest` names whose bare form another provider serves. Or use the API:

```bash
curl -X POST http://localhost/api/model-aliases \
  -H 'Content-Type: application/json' \
  -d '{"alias": "anthropic/claude-sonnet-4-5", "canonical": "claude-sonnet-4-5"}'
```

Aliases combine with API key locality: a local-only key asking for `vendor/model` reaches a local provider that serves `model`.

## Model Groups

A model group is a name that clients ask for as if it were a model. `vision` might hold `llava:13b`, `qwen2.5-vl` and `gpt-4o`. `coding` might hold `qwen2.5-coder:32b` on your GPU box and `deepseek-coder` anywhere. A request for `"model": "coding"` goes to the best member that can serve it right now, scored by the key's routing mode just as a model's providers are. In latency mode, a loaded small model beats a cold large one. In cheapest mode, the cheaper member wins.

Each member is one of these:

- **A model name**, served by any provider that has it, including under an [alias](#model-aliases).
- **A model on one provider**, such as `qwen2.5-coder:32b` only on `gpu-box`.

| | Meaning |
|---|---|
| Alias | The same model under another name |
| Fallback | Try this other model when mine is unavailable |
| Group | Any of these models will do; pick the best now |

Groups cost nothing extra per request. The routing table holds a ranked candidate list for each group, built in the background from its members' candidates, so routing a group name is the same lookup as routing a model name. A conversation stays on the member model and provider it started on (see [session affinity](#session-affinity)).

Groups combine with the other routing features:

- A model can fall back to a group, and a group can fall back to a model.
- A pin on a group name pins the provider. The best member that provider serves is used.
- API key locality and hub sharing limit which members can be used.
- A decision policy can send requests to a group.

Groups appear in `/api/tags` and `/v1/models` while at least one member can be served, with `"family": "group"` and the members in `details`. The request log shows the member that ran under the group name, and `/metrics` counts routes per group and member.

A group cannot have the name of a model a provider serves, an alias or another group, and groups do not contain other groups. If a provider later starts serving a model with the group's name, the group wins and the dashboard's routing table reports it.

Manage groups under **Groups** on the Models tab. **Edit members** opens a checklist of models with a search box: with **All providers** chosen a checked model is a member on any provider, and with one provider chosen it is a member only on that provider. Or use the API:

```bash
# Create a group with two members, one of them only on provider 3
curl -X POST http://localhost/api/model-groups \
  -H 'Content-Type: application/json' \
  -d '{"name": "coding", "description": "Good at code",
       "members": [{"model_name": "qwen2.5-coder:32b", "provider_id": 3},
                   {"model_name": "deepseek-coder"}]}'

# List groups, their members and where each routing mode sends them now
curl http://localhost/api/model-groups

# Add or remove a member, rename or delete a group (by id)
curl -X POST http://localhost/api/model-groups/1/members \
  -H 'Content-Type: application/json' -d '{"model_name": "codestral"}'
curl -X DELETE http://localhost/api/model-groups/1/members/2
# Replace all members at once
curl -X PUT http://localhost/api/model-groups/1/members \
  -H 'Content-Type: application/json' \
  -d '{"members": [{"model_name": "codestral"}, {"model_name": "qwen3:14b", "provider_id": 3}]}'
curl -X PATCH http://localhost/api/model-groups/1 \
  -H 'Content-Type: application/json' -d '{"name": "code"}'
curl -X DELETE http://localhost/api/model-groups/1
```

### Private Groups

Any signed-in user can define model groups of their own under **My model groups**. A private group works like the router-wide groups above, but only for its owner: requests made with API keys they issued themselves, and their dashboard chats. Unless its owner shares it, nobody else sees it, in model listings or anywhere else, and asking for it with another key gets 404.

- **Names** only have to be unique among the owner's own groups. A private group may have the same name as a served model or a router-wide group; for the owner, their group wins, and their model listings show the group in its place (or nothing, while nothing serves the group).
- **Members** are models, on any provider or on one, as for router-wide groups. A member can't be a group (router-wide or private), but it can have the group's own name: `llama` with members `llama` and `qwen3` means "the real llama, or qwen3". A group has at most 50 members, and a user at most `LLAMA_ROUTER_MAX_MODEL_GROUPS_PER_USER` groups (20 by default).
- **Limits still apply.** The key's locality, spend cap and quotas work as for any request. A key that an admin limited to some models can use a private group only if it may use every member, so grouping models never widens a key.
- **Not included:** pins, fallbacks, chaos mode and decision policies name router-wide models and don't apply to private groups. A hub never routes to one. `/metrics` doesn't count private groups, so their names stay private.

Private groups cost no more per request than router-wide ones. The routing table compiles every user's groups, and the shared groups each user opted in to, when it rebuilds, so resolving one is a single dictionary lookup on the user, and nothing at all when nobody has a private group.

#### Sharing a group

Tick **Share with everyone** on a group (off by default) to offer it to every other user. Sharing alone changes nothing for anyone: other users see it under **Shared by others** on their **My model groups** page, with who shares it and its members, and only those who **opt in** can use it. For them it then works like one of their own groups: from their own API keys and chats, by its name, with their own keys' limits.

- **Shadowing.** An opted-in group wins over a router-wide group or a model of the same name, for that user only. The page says so before and after opting in ("Opting in replaces the router-wide group chat for you").
- **Name clashes.** A user's own group always wins over a shared one of the same name, and a user can't opt in to two shared groups of one name (or one their own group already has); the page explains when one is hidden.
- **The owner stays in charge.** Changes to members apply to everyone who opted in. Unsharing a group drops every opt-in to it (sharing it again doesn't restore them), and so does deleting the group or its owner. The owner's list shows how many users opted in.

```bash
# As a signed-in user (session cookie)
curl -X POST http://localhost/api/my-groups -b cookies.txt \
  -H 'Content-Type: application/json' \
  -d '{"name": "coder", "members": [{"model_name": "qwen2.5-coder:32b"}, {"model_name": "deepseek-coder"}]}'
curl http://localhost/api/my-groups -b cookies.txt
# Rename, change the description, or replace all members (in order)
curl -X PATCH http://localhost/api/my-groups/1 -b cookies.txt \
  -H 'Content-Type: application/json' -d '{"members": [{"model_name": "codestral"}]}'
curl -X DELETE http://localhost/api/my-groups/1 -b cookies.txt
# Share one (or "shared": false to stop sharing)
curl -X PATCH http://localhost/api/my-groups/1 -b cookies.txt \
  -H 'Content-Type: application/json' -d '{"shared": true}'
# Other users' shared groups, and opting in or out of one
curl http://localhost/api/shared-groups -b cookies.txt
curl -X POST http://localhost/api/shared-groups/7/opt-in -b cookies.txt
curl -X DELETE http://localhost/api/shared-groups/7/opt-in -b cookies.txt
```

## Editing API Keys

Every setting chosen when a key was created can be changed afterwards: its label, routing priority, fallback, session affinity, providers and daily spend cap. Use **Edit** on the **API Keys** tab, or the API (fields left out stay as they are):

```bash
curl -X PATCH http://localhost/api/keys/1 \
  -H 'Content-Type: application/json' \
  -d '{"routing_mode":"latency","daily_spend_cap_usd":5}'
```

Editing never changes the key itself. To replace a key that may have leaked, use **Regenerate secret** (`POST /api/keys/1/regenerate`): the key gets a new secret, shown once, and keeps its id, settings, pins, decision policy and usage history. The old secret stops working at once.

`POST /api/keys/{id}/spend-cap` and `POST /api/keys/{id}/locality` still work but are deprecated; use `PATCH /api/keys/{id}`.

## Limiting a Key to Some Models

By default an API key can use every model, alias and model group the router serves. To limit one, choose **Only these** under "Models this key can use" when creating or editing it, and tick the groups and models it may use (or type a model name that isn't served right now).

- A model is allowed under any of its aliases.
- Allowing a group lets the key ask for the group's name. It does **not** allow the group's member models by their own names; tick those too if the key should use them directly.
- A request for anything else is refused with HTTP 403. Fallbacks never lead a key to a model it may not use, chaos mode picks only among allowed models, and if a key's decision policy picks a model the key may not use, the request runs on the model the client asked for. The decision model a policy asks its questions of is the administrator's and is not limited.
- `/api/tags`, `/v1/models` and `/api/ps` list only what the key may use.
- The **Route Explorer** applies the key's list when you pick a key: it says when the key may not use the model, and marks fallbacks it skips.
- Deleting a group removes it from every key's list. A limited key whose list ends up empty can use nothing; it never becomes unlimited.

Users can limit their own keys the same way on **My API keys**. In the API, `allowed` is `null` for any model, or the models and group ids:

```bash
curl -X PATCH http://localhost/api/keys/1 \
  -H 'Content-Type: application/json' \
  -d '{"allowed": {"models": ["llama3.2:latest"], "groups": [2]}}'
```

`GET /api/my-keys/allowable` lists the groups and model names a key can be limited to.

## Limiting a Key to Some Providers

By default the router may send a key's requests to any provider (within the key's local or cloud limit). To limit one, choose **Only these** under "Providers this key can use" when creating or editing it, and tick the providers.

- Requests with the key go only to those providers. When none of them can serve a request (offline, the model isn't there, or they already failed this request), it is refused with HTTP 503 and `Retry-After`. It is **never** sent to another provider, whatever the key's fallback setting; a model fallback is followed only onto a model one of the key's providers serves. A model no provider serves still gets the usual "not found".
- Routing ranks candidates among the key's providers only, so one of them in a weaker tier (failing recently, say) is still used rather than the request being refused because a provider outside the list is healthier. The routing table builds that ranking for each provider list on first use and keeps it until the table is rebuilt.
- The list narrows the key's locality, never widens it. A key past its daily spend cap whose providers are all cloud gets 429.
- Failover after an upstream error moves only to another of the key's providers. Chaos mode picks only among them. A pin to a provider outside the list is ignored (refused with 503 when pins are strict), and new pins must name a provider in the list.
- The **Route Explorer** shows the list and marks every other provider as excluded.
- Deleting a provider removes it from every key's list. A limited key whose list ends up empty can use nothing; it never becomes unlimited.

Users can limit their own keys the same way on **My API keys**. In the API, `allowed_providers` is `null` for any provider, or a list of provider ids:

```bash
curl -X PATCH http://localhost/api/keys/1 \
  -H 'Content-Type: application/json' \
  -d '{"allowed_providers": [2, 5]}'
```

`GET /api/my-keys/allowable` lists the providers (`all_providers`) a key can be limited to.

## API Key Model Pinning

API keys can optionally pin specific models to specific providers. When a pinned model is requested with that key, llama-router always chooses the configured provider for that model (if available), bypassing latency/throughput scoring.

You can configure pins from the **API Keys** tab in the dashboard, or with the REST API:

```bash
# Pin a model to a provider for API key 1
curl -X POST http://localhost/api/keys/1/pins \
  -H 'Content-Type: application/json' \
  -d '{"model_name":"llama3.2:latest","provider_id":2}'

# List pins for API key 1
curl http://localhost/api/keys/1/pins

# Remove a pin
curl -X DELETE http://localhost/api/keys/1/pins/llama3.2:latest
```

When the pinned provider can't serve the model (it is offline, no longer lists the model, or is outside the key's locality), what happens depends on the key's **Pins are strict** setting (`strict_pins`):

- **Off** (the default): another provider serves the model, as if there were no pin.
- **On**: the request is refused with HTTP 503 and `Retry-After`. It is never sent to another provider or down the fallback chain, even with fallback allowed, and the refusal goes to the request log. A strict key past its daily spend cap with a cloud pin gets 429 rather than being moved to a local provider.

## Keys Users Issue Themselves

Every signed-in dashboard user, admin or not, can issue themselves API keys under **My API keys** (top right). They pick the routing priority, fallback, session affinity and strict pins. Which providers the key may use and its daily spend cap come from limits an admin sets on the **API Keys** tab; until then, self-issued keys can use local providers only. Admins see each key's owner in the keys table and can change or revoke it there. Users can edit their own keys' label, routing priority, fallback, session affinity and strict pins (`PATCH /api/my-keys/{id}`), pin models to providers (**Pins**, or `GET`/`POST`/`DELETE /api/my-keys/{id}/pins`, which also shows and removes pins an admin set; a pin must name a model the key may use and a provider inside its locality, at most `LLAMA_ROUTER_MAX_PINS_PER_KEY` per key), regenerate their secrets (`POST /api/my-keys/{id}/regenerate`) and revoke them; providers and spend cap stay as the admin set them. Deleting a user deletes the keys they issued.

## Management Keys

A management key lets a script, such as an onboarding bot, call the
dashboard's management API without a dashboard account. An administrator
issues it under **Management keys** on the **Users** page, picks its
privileges and, optionally, an expiry in days. The key (`lrm_...`) is shown
once.

| Privilege | Allows |
|-----------|--------|
| `keys:read` | `GET /api/keys`, usage by key and provider (`GET /api/keys/usage`), and the keys' pins and decision policies |
| `keys:write` | Issue, configure and revoke API keys (`/api/keys/...`) |
| `models:read` | Read model aliases, fallbacks, groups, the routing table and `/api/routing/explain` (explaining by `key_id` also needs `keys:read`) |
| `models:write` | Change model aliases, fallbacks and groups; rebuild the routing table |
| `status:read` | `GET /api/status`, as a dashboard viewer sees it |

A `write` privilege includes the matching `read` one. Send the key to the
dashboard port:

```bash
curl -X POST http://localhost/api/keys/generate \
  -H 'Authorization: Bearer lrm_...' -H 'Content-Type: application/json' \
  -d '{"routing_mode": "balanced", "daily_spend_cap_usd": 5}'
curl http://localhost/api/keys -H 'Authorization: Bearer lrm_...'
curl -X DELETE http://localhost/api/keys/7 -H 'Authorization: Bearer lrm_...'
```

A management key cannot open dashboard pages, manage dashboard accounts,
issue or revoke management keys, or reach any endpoint its privileges do
not cover; those requests get 403. Unknown, revoked and expired keys get
401. Requests that change something are logged with the key's name.
Administrators can also manage these keys at `/api/management-keys`
(GET, POST `{name, privileges, expires_in_days}`, DELETE `/{id}`), signed in
to the dashboard. Management keys only matter once dashboard accounts
exist; before that the dashboard is open to everyone.

## Cloud Services

The **Add Provider** dialog starts from a self-hosted server or one of these presets: OpenAI, OpenRouter, Anthropic, Perplexity, Groq, Together AI, Fireworks AI, DeepSeek, Mistral AI, Google Gemini, xAI, Cerebras, DeepInfra, Ollama Cloud, Azure OpenAI and TypeSafe (Jev, for [decision requests](#decision-models) only). A preset fills in the URL, protocol, key header and any extra headers; you add a name and a key.

To attach a service without the dashboard, set its key in the environment. At startup the router creates a provider for each preset whose key is set, or updates the key of the one it created before:

```bash
LLAMA_ROUTER_PROVIDER_OPENAI_API_KEY=sk-...
LLAMA_ROUTER_PROVIDER_OPENROUTER_API_KEY=sk-or-...
LLAMA_ROUTER_PROVIDER_AZURE_OPENAI_API_KEY=...
LLAMA_ROUTER_PROVIDER_AZURE_OPENAI_RESOURCE=my-resource
```

An OpenAI-compatible address can be the server root (`http://gpu:8080`, API under `/v1`) or the API base itself (`https://openrouter.ai/api/v1`); a URL ending in a version segment is taken as the API base.

Each provider can also carry extra headers (one `Name: value` per line) and models added by hand, for services whose model list is missing or incomplete. Added models stay listed if the service's own list fails.

`tests/test_cloud_presets_live.py` checks each preset against the real service when its key variable is set.

### Running cloud providers

- **Benchmarks cost money.** The idle auto-benchmarker and **Fill missing benchmarks** skip cloud providers; a provider's **Auto-benchmark** setting overrides that either way. A manual benchmark on a cloud provider asks first. Cloud benchmarks record no cold start, and cloud models always count as loaded.
- **429 means busy, not broken.** When any provider answers HTTP 429, it is routed around for its `Retry-After` period (10 seconds without one, at most five minutes) as long as another provider can take the request. A 429 does not count toward its failure rate.
- **Big catalogs.** A provider's **Model filter** (patterns such as `anthropic/claude-*`, one per line) keeps only the listed models that match; models added by hand are always kept. The OpenRouter preset starts with a filter for the main model families.
- **Slow responses.** A provider's **Read timeout** replaces the default 120 seconds.

## Second factor for local dashboard accounts

Local accounts support password + WebAuthn without an SSO provider. Use a
passkey (Touch ID, Windows Hello or a phone) or a security key supporting user
verification with a PIN or biometrics. There is no rotating code to type.

Serve the dashboard at a stable HTTPS hostname and configure:

```dotenv
LLAMA_ROUTER_DASHBOARD_WEBAUTHN_ORIGIN=https://llm.example.org
LLAMA_ROUTER_DASHBOARD_COOKIE_SECURE=true
LLAMA_ROUTER_DASHBOARD_REQUIRE_SECOND_FACTOR=true
```

The origin has no path or trailing slash. The server checks it explicitly;
it never derives the WebAuthn identity from request or forwarded headers.
HTTP is supported only on `localhost` for development. Changing the hostname
requires registering authenticators again.

With enforcement enabled, **every local user, including administrators, must
complete second factor**. Existing password-only sessions must sign in again.
Users without a registered authenticator enter their password and go through
restricted enrollment before getting dashboard access. Create the first
administrator using `LLAMA_ROUTER_ADMIN_USERNAME` and
`LLAMA_ROUTER_ADMIN_PASSWORD` before startup.
SSO accounts continue to follow the identity provider's authentication policy.
API keys and management keys keep their existing authentication.

Set `LLAMA_ROUTER_DASHBOARD_REQUIRE_SECOND_FACTOR=false` to make enrollment
optional. Users can enroll on their **Account** page, opened by clicking their
username. Once enrolled, that account always requires its second factor even
when the global policy is optional. Turning the policy off does not remove anyone's authenticators.

The Account page lets users register several named authenticators, remove a
replaced device and generate recovery codes. Register a replacement before
removing the last authenticator. Enrollment and device removal revoke older
sessions.

Save the ten recovery codes displayed after first enrollment. Each is a
single-use alternative to WebAuthn **after entering the password**. Only hashes
are stored; generating new codes invalidates the previous set. A recovery login
opens the Account page so you can add a replacement device.

If all devices and recovery codes are lost, an operator with access to the
server can reset a local user's second factor:

```bash
docker compose exec llama-router llama-router --reset-dashboard-second-factor USERNAME
```

Outside Docker, run `llama-router --reset-dashboard-second-factor USERNAME`
with the same database configuration as the server. This deletes that user's
WebAuthn credentials and recovery codes and revokes their sessions and pending
logins. It leaves their password unchanged. If enforcement is enabled, the user
must enroll again after entering their password.

## Single sign-on (OpenID Connect)

The dashboard can sign people in through an OpenID Connect provider such as Authentik, Keycloak, Okta, Entra ID or dex. Members of an admin group become administrators. Everyone else who signs in is a read-only viewer who may chat and [issue themselves API keys](#keys-users-issue-themselves). The **Log** tab shows viewers only requests made with their own current API keys; requests without a key or with a deleted key remain admin-only. Backend error details are shown only to admins. Local accounts keep working alongside SSO unless you turn password sign-in off.

Register a confidential client at your provider with this redirect URI:

```
https://<dashboard host>/login/oidc/callback
```

Then set:

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_ROUTER_OIDC_ISSUER` | empty | Issuer URL. Empty turns SSO off. |
| `LLAMA_ROUTER_OIDC_CLIENT_ID` | empty | Client ID. |
| `LLAMA_ROUTER_OIDC_CLIENT_SECRET` | empty | Client secret. |
| `LLAMA_ROUTER_OIDC_ADMIN_GROUP` | empty | Members are administrators. |
| `LLAMA_ROUTER_OIDC_ALLOWED_GROUP` | empty | If set, only members (and admins) may sign in. |
| `LLAMA_ROUTER_OIDC_REQUIRE_APPROVAL` | `false` | New SSO accounts wait for an administrator to approve them on the **Users** page. |
| `LLAMA_ROUTER_OIDC_GROUPS_CLAIM` | `groups` | Claim holding the groups. Dots reach nested claims. |
| `LLAMA_ROUTER_OIDC_SCOPES` | `openid profile email groups` | Requested scopes. |
| `LLAMA_ROUTER_OIDC_REDIRECT_BASE_URL` | empty | External dashboard URL, e.g. `https://llm.example.org`. Empty uses the request's host and `X-Forwarded-*` headers. |
| `LLAMA_ROUTER_OIDC_DISPLAY_NAME` | `single sign-on` | Button text: "Sign in with ...". |
| `LLAMA_ROUTER_OIDC_ONLY` | `false` | Hide the password form and refuse password sign-in. Ignored without an admin group, since only a local account could administer. |
| `LLAMA_ROUTER_OIDC_LOGOUT_AT_IDP` | `false` | Also end the session at the provider on logout. |
| `LLAMA_ROUTER_OIDC_ALLOW_INSECURE` | `false` | Allow an `http://` issuer, for local testing only. |

Session cookies are marked Secure when the request arrives over HTTPS or with `X-Forwarded-Proto: https` from a reverse proxy; set `LLAMA_ROUTER_DASHBOARD_COOKIE_SECURE=true` to always mark them. The **Users** page shows the issuer, callback URL and group rules in effect, and marks SSO accounts.

Set at least one of `LLAMA_ROUTER_OIDC_ALLOWED_GROUP`, `LLAMA_ROUTER_OIDC_ADMIN_GROUP` or `LLAMA_ROUTER_OIDC_REQUIRE_APPROVAL`. With none of them, anyone your provider authenticates (for Google, any Google account) can use the dashboard; the router logs an error at startup and the **Users** page shows a warning.

How accounts behave:

- **First sign-in creates the account.** It is matched to the provider by issuer and subject, never by email, so SSO cannot take over a local account. If the username is taken, a number is appended.
- **Roles follow the provider.** The admin flag is recomputed from the groups claim at every sign-in; a change ends the account's other sessions. SSO sessions last up to 12 hours (local ones 14 days), so someone removed at the provider loses the dashboard within half a day.
- **Approval.** With `LLAMA_ROUTER_OIDC_REQUIRE_APPROVAL`, a new SSO account is created as *Pending approval* and told so at sign-in; an administrator clicks **Approve** on the **Users** page. The very first account is approved automatically. Existing accounts are not affected.
- **Groups.** If the ID token has no groups claim, the userinfo endpoint is asked.
- **No passwords.** SSO accounts cannot use password sign-in and cannot be given a password.
- **Signing out.** **Everywhere** next to **Log out** ends all of your sessions; **Sign out** on the **Users** page does it for another account. Changing a password does it too.
- **Removing access.** Deleting an SSO account on the **Users** page signs it out, but the account is recreated at the person's next sign-in. To keep someone out, remove them at the provider or set `LLAMA_ROUTER_OIDC_ALLOWED_GROUP`.
- **First account.** With no accounts at all, the dashboard is locked. Create the first administrator with `LLAMA_ROUTER_ADMIN_USERNAME` and `LLAMA_ROUTER_ADMIN_PASSWORD`, or, if an admin group is set, by signing in through SSO as a member of it. Without an admin group SSO cannot create the first account, since whoever signed in first would own the router.
- **Break-glass.** Keep one local administrator, or use the lockout steps above, in case the provider is unreachable.

Provider notes:

- **Authentik:** add the `groups` scope mapping to the provider. Group names appear as-is.
- **Keycloak:** add a *Group Membership* mapper with "Full group path" off, or use realm roles with `LLAMA_ROUTER_OIDC_GROUPS_CLAIM=realm_access.roles`.
- **Okta:** add a `groups` claim with a filter on the authorization server.
- **Entra ID:** group claims carry object IDs, not names, so use the group's ID as the admin group. Users in many groups get an overage marker instead of a list, so app roles with `LLAMA_ROUTER_OIDC_GROUPS_CLAIM=roles` are more reliable.
- **Google:** has no groups claim. Leave the admin group empty, create the first administrator with `LLAMA_ROUTER_ADMIN_USERNAME` and `LLAMA_ROUTER_ADMIN_PASSWORD`, and promote others by hand.

To try it locally, start the mock provider in `docker-compose.yaml`. It shows a form where you type any subject and claims, such as `{"preferred_username": "ada", "groups": ["router-admins"]}`:

```bash
docker compose --profile oidc up -d mock-oidc
```

Then run the router on the host with SSO pointed at it:

```bash
LLAMA_ROUTER_OIDC_ISSUER=http://localhost:18080/default LLAMA_ROUTER_OIDC_ALLOW_INSECURE=true LLAMA_ROUTER_OIDC_CLIENT_ID=llama-router LLAMA_ROUTER_OIDC_CLIENT_SECRET=dev LLAMA_ROUTER_OIDC_ADMIN_GROUP=router-admins LLAMA_ROUTER_DASHBOARD_PORT=8099 uv run llama-router
```

## Connecting routers: hubs and workers

One llama-router can serve as a **hub** for others. A **worker** is a llama-router that opens a single outbound WebSocket to the hub and serves the inference jobs the hub sends down it. The worker needs no open ports, port forwarding, or VPN, so it works from a home network, behind NAT, or while the machine is on another tailnet or VPN. Nothing on the worker's network becomes reachable from the hub.

**On the hub:** open the dashboard **Workers** tab, enter a name, and click **Create worker token**. The token is shown once. The worker also appears on the **Providers** tab and is routed to like any other provider once it connects.

**On the worker:** open its **Workers** tab, paste the hub URL and token under **Serve a hub from this router**, and save. Or set the environment variables:

```bash
LLAMA_ROUTER_WORKER_HUB_URL=https://llm.example.org
LLAMA_ROUTER_WORKER_TOKEN=lrw_...
```

The hub listens at `/worker/ws` on the Ollama API port (11434). A hub URL of `https://host`, `wss://host`, or `http://host:11434` all work. Use TLS when workers connect over the internet; a reverse proxy in front of port 11434 is the easiest way. With `API_ON_DASHBOARD_PORT=true` the socket is on the dashboard port too, so one proxy in front of port 80 serves the dashboard, the APIs and workers, and the hub URL is just `https://host`.

**Users' own workers.** A user who is not an administrator can register a worker on **My workers**. It is private: only requests made with their API keys, and their chats, can use it, and other users don't see its providers or models. They can offer it to everyone, but it stays private until an administrator approves on the **Workers** tab. Administrators with an email address on their Account page are emailed about new workers and offers (this needs `LLAMA_ROUTER_SMTP_HOST`). See [docs/workers.md](docs/workers.md#workers-users-register-for-themselves).

**What a worker serves.** Jobs run against the worker's own Ollama and OpenAI APIs, so the worker shares whatever providers it has. Only chat, generate, completions, embeddings, reranking, responses, images, audio, decisions, and model listing are allowed. Model pulls and deletes from the hub are refused unless `WORKER_ALLOW_ADMIN=true`. To point a worker straight at a local Ollama instead of its own router, set `WORKER_OLLAMA_URL`.

**Reliability.** The worker reconnects with capped exponential backoff and jitter, and WebSocket pings detect dead links within about 40 seconds. A revoked or rotated token stops reconnect attempts for five minutes at a time. Each machine needs its own token; a second connection with the same token replaces the first.

**Privacy.** A worker sees the prompts it serves. Make that clear to whoever uses the hub.

**Loops.** Do not add the hub as a provider on a worker that relays to its own router, or a request can bounce between them. If a worker also wants to use the hub's models, point the worker's upstream at its local Ollama with `WORKER_OLLAMA_URL`.

See [docs/workers.md](docs/workers.md) for the wire protocol.

## Hugging Face Downloads

The Models tab can download GGUF models from Hugging Face and deliver them to
providers:

- **Ollama providers:** the router uploads the file as a blob and creates the
  model, so remote Ollama servers need no internet access or shared disk.
  Name the model yourself or let the router derive one, such as
  `qwen3-8b:q4_k_m`.
- **llama.cpp providers:** mount `LLAMA_ROUTER_HF_MODELS_DIR` into the server's
  `--models-dir` (router mode). The router then only refreshes the provider so
  the new model is discovered.

Worker providers are not push targets, since the worker link buffers whole
request bodies; download on the worker itself instead.

Use **List files** to preview what a pattern selects, then click a file to pick
one quant. Split GGUF files work through a shared volume but cannot be pushed
to Ollama. Set `HF_TOKEN` for gated or private repositories and `HF_ENDPOINT`
for a mirror; see `.env.example` for the full list of variables.

These downloads go through the [archive](#hugging-face-archive), and
`LLAMA_ROUTER_HF_MODELS_DIR` gets hard links to the archived files, so a model
takes disk space once. That needs both directories on the same file system, as
in the Docker image; otherwise files are copied. **Models downloaded with the
router's `HF_TOKEN` can then be read by everyone who can reach the archive.**
With the archive off or its disk nearly full, the `hf` CLI downloads instead.

## Hugging Face Archive

Point a Hugging Face client at the router and every model it downloads is kept:

```bash
export HF_ENDPOINT=http://router.local:9210
hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf
llama-server -hf ggml-org/gemma-3-4b-it-GGUF
```

The first download streams from Hugging Face while it is stored. Later ones
come from the archive's disk.

**It is an archive, not a cache.** Nothing expires and nothing is evicted.
While Hugging Face has a model, `main` means what it means there, and earlier
versions are kept too. If the model is gated, made private or deleted, or
Hugging Face cannot be reached, `main` means the last version you archived.
When the disk is nearly full (`LLAMA_ROUTER_HF_ARCHIVE_MIN_FREE_BYTES`), new
files are passed on without being stored.

**What is kept** is what clients asked for, such as one quantization, plus the
full list of the version's files. A download goes on to the end even if the
client that started it disconnects.

**Who can read it.** The archive has no sign-in, so it listens on `127.0.0.1`
until you set `LLAMA_ROUTER_HF_ARCHIVE_HOST=0.0.0.0` (and, in Docker, publish
port 9210). Open it only to a trusted network, never to the internet:

- Everyone who can reach it can read everything in it, **including private and
  gated models** that someone downloaded through it with their own token.
- A client's `HF_TOKEN` is used for that client's downloads and never stored,
  but it crosses your network in the clear unless a proxy adds TLS.
- `LLAMA_ROUTER_HF_ARCHIVE_TOKEN` is used for clients that send no token. It
  lets all of them download whatever that token can.

**Managing it.** The dashboard's Archive page (Tools menu) lists each model
with its versions, how complete they are and whether Hugging Face still offers
it, and warns about files that disappeared from the current version, damaged
files and a filling disk. Everyone who can sign in can see it. Administrators
can also:

- archive a whole model, using the router's `HF_TOKEN` or else
  `LLAMA_ROUTER_HF_ARCHIVE_TOKEN`;
- pin `main` to an archived version, whatever Hugging Face says;
- delete a version or a model. Nothing else ever deletes archived files. Files
  the router downloaded for its providers stay in `LLAMA_ROUTER_HF_MODELS_DIR`.

Once a day the router asks Hugging Face about each model, and reads back files
it has not checked against their hash for 30 days. One that no longer matches
is moved to `damaged/`, and fetched again when next asked for; files the router
linked to it for its providers are then replaced too.

**Clients.** `hf`, anything else built on `huggingface_hub` (Transformers,
vLLM) and llama.cpp's `-hf` honour `HF_ENDPOINT`. Ollama does not. Datasets,
Spaces and searches are passed on to Hugging Face and not kept; uploads are
not supported.

**Files over 50 GB.** `huggingface_hub` refuses to download a single file this
large without Hugging Face's Xet protocol, which would go around the archive.
Most large models are split into smaller files. llama.cpp has no such limit.

**On disk** (`LLAMA_ROUTER_HF_ARCHIVE_DIR`) the archive is plain files: each
version's are under `models/<owner>/<name>/commits/<commit>/files/`, as links
into `blobs/`, where each file is named by its content hash. You can use or
copy them without the router (`cp -L`, `rsync -L`). Files are checked against
their hash before they are stored.

## Pulling Ollama Models

An Ollama provider's page has a **Pull Model** box, which asks that Ollama
server to download a model from its registry. It also offers the models your
other Ollama providers have.

Versions before 0.36 could route pulls through a built-in cache of the Ollama
registry. Upgrading leaves its files alone; once you have no use for them,
delete the `model_cache` directory from the data volume. Ollama still stores
models pulled through it as `host:9200/library/name`. The router shows and
routes them as `name`, as long as `LLAMA_ROUTER_CACHE_EXTERNAL_HOST` (and
`LLAMA_ROUTER_CACHE_PORT`, if you changed it) stay set as they were.

## Health Check

The dashboard port answers `GET /healthz` with `{"status": "ok"}` whenever the process is up, with no sign-in and no database work. The production compose file's health check uses it.

A health check polling every few seconds fills the access log. Set `LLAMA_ROUTER_QUIET_HEALTH_CHECKS=true` to leave successful `GET /healthz` and `GET /health` requests out of it; failed ones are still logged.

The dashboard port also answers `GET /metrics` with Prometheus metrics (providers, addresses, benchmarks, live request outcomes, workers, routing table). Scrapers send `Authorization: Bearer $LLAMA_ROUTER_METRICS_TOKEN`; see [docs/metrics.md](docs/metrics.md).

All three API ports also expose `GET /health`, which returns JSON:

```json
{"status": "ok", "version": "0.7.8", "providers": 3, "providers_online": 2}
```

The dashboard port includes provider counts; the Ollama (11434) and OpenAI (8080) ports return a minimal response.

## Configuration

All settings are configured via environment variables, most with the prefix `LLAMA_ROUTER_`. [docs/configuration.md](docs/configuration.md) describes every one, and [`.env.example`](.env.example) lists them for copying into `.env`.

### One port for everything

With `LLAMA_ROUTER_API_ON_DASHBOARD_PORT=true`, the dashboard port answers every Ollama and OpenAI API route, the decision routes, and the worker socket alongside the UI. Ports 11434 and 8080 still listen, so existing clients keep working.

```bash
curl http://localhost/api/tags
curl http://localhost/v1/chat/completions -H 'API-KEY: lr_...' \
  -d '{"model": "llama3.2", "messages": [{"role": "user", "content": "hi"}]}'
```

A request goes to the API when its path and method match an API route; the rest goes to the dashboard. `GET /decisions` is the dashboard page and `POST /decisions` is the API. `/health` stays the dashboard's.

API requests on the dashboard port are checked by API key, not by dashboard login. Anyone who can reach port 80 can reach the API, so require API keys (leave unauthenticated access off) before exposing it.

### Behind a reverse proxy

Set `LLAMA_ROUTER_TRUSTED_PROXIES` to the proxy's address (IPs or CIDRs, comma-separated) whenever the router sits behind a reverse proxy. The router believes `X-Forwarded-For` only from those addresses; without the setting every client appears as the proxy, so one person's failed sign-ins throttle everyone and the request log shows only the proxy. The router logs a warning the first time a sign-in arrives with `X-Forwarded-For` from an address not in the list.

### Requests without an API key

New installs require an API key on every API request. **Accept requests without an API key** under *Authentication Policy* on the **API Keys** tab lets clients without one through; llama-router logs a warning at startup while it is on. A request that sends a key that is wrong, revoked or expired is always refused with 401, even then.

Routers that were already set up keep the setting they had: earlier versions accepted requests without a key by default, and upgrading does not change a router that already has providers, API keys or dashboard accounts. Check the setting after upgrading if you meant to require keys.

### Migrating data from SQLite to PostgreSQL

Use the bundled CLI after creating an empty PostgreSQL database and granting a user DDL rights (Alembic will create tables).

1. The Docker image already has the PostgreSQL drivers, so run the tool there with `docker compose exec llama-router llama-router-migrate-sqlite-pg …`. Elsewhere, install the Postgres extra first: `pip install 'llama-router[postgres]'`.
2. Run:

```bash
llama-router-migrate-sqlite-pg \
  --sqlite /path/to/llama_router.db \
  --postgres postgresql+psycopg://USER:PASSWORD@HOST:5432/DATABASE
```

The tool applies Alembic on the target, truncates all application tables (not `alembic_version`), copies rows in foreign-key order so IDs stay stable, then resets sequences. Your SQLite file should already match the current schema (run the app against SQLite once so migrations are applied there, or use a backup from a recent version).

You can pass `postgresql+asyncpg://…` and it will be rewritten to `postgresql+psycopg://…` for the sync copy step.

## Running it

### With Docker

The released image is on `ghcr.io/romkey/llama-router`. Copy [`docker-compose.prod.yaml`](docker-compose.prod.yaml) and [`.env.example`](.env.example) (as `.env`, then edit it) into a directory and run:

```bash
docker compose -f docker-compose.prod.yaml up -d
```

Before the first start, set `LLAMA_ROUTER_ADMIN_USERNAME` and `LLAMA_ROUTER_ADMIN_PASSWORD` (at least 8 characters) in `.env`: llama-router creates that administrator at startup when there are no dashboard accounts yet. There is no way to create the first account from the web; until one exists the dashboard only shows a page asking for these variables. Once any account exists they are ignored, so you can remove them.

Open http://localhost, sign in and add your backends. The database and Hugging Face downloads live on the `llama-router-data` volume at `/app/data`. Set `APP_VERSION=0.21.0` to pin a release instead of `latest`.

The container runs as user 10001 with a read-only root filesystem and no capabilities. A data volume created by an image older than 0.22 is owned by root; give it to the new user once:

```bash
docker compose -f docker-compose.prod.yaml run --rm --user root llama-router chown -R 10001:10001 /app/data
```

Release images after 0.26.1 are signed with [cosign](https://docs.sigstore.dev/) keyless signing by the release workflow. To check one before running it:

```bash
cosign verify ghcr.io/romkey/llama-router:latest \
  --certificate-identity-regexp '^https://github.com/romkey/llama-router/\.github/workflows/release\.yaml@' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

### With pip

Python 3.14 or newer:

```bash
pip install git+https://github.com/romkey/llama-router
llama-router
```

Add `[postgres]` or `[mysql]` for those databases (the Docker image already includes both), e.g. `pip install 'llama-router[postgres] @ git+https://github.com/romkey/llama-router'`. pip ignores `uv.lock`, so it may install newer dependency versions than the ones tested; uv (below) installs exactly the tested ones. Without Docker, the database, cache and downloads go in the current directory unless configured otherwise.

### Dashboard login lockout (forgot password)

The dashboard always requires sign-in. Passwords are stored hashed; they cannot be read back. After five failed password sign-ins in a row, from one address or for one username, further attempts get HTTP 429 for a delay that doubles with each failure, up to five minutes; a restart clears it. If you lose the password, clear the dashboard user table and restart with `LLAMA_ROUTER_ADMIN_USERNAME` and `LLAMA_ROUTER_ADMIN_PASSWORD` set; the new administrator is created at startup. The dashboard stays locked while there are no accounts.

**Docker Compose** (the image keeps the database at `/app/data/llama_router.db`; with the development setup, drop `-f docker-compose.prod.yaml`):

```bash
docker compose -f docker-compose.prod.yaml exec llama-router python -c "import sqlite3; c=sqlite3.connect('/app/data/llama_router.db'); c.execute('DELETE FROM dashboard_users'); c.commit(); c.close()"
docker compose -f docker-compose.prod.yaml restart llama-router
```

The first command removes **all** dashboard accounts. Set `LLAMA_ROUTER_ADMIN_USERNAME` and `LLAMA_ROUTER_ADMIN_PASSWORD` in `.env` before the restart, which creates the new administrator.

If you set `LLAMA_ROUTER_DATABASE_PATH` to something else, use that path inside the `sqlite3.connect(...)` call. For a local SQLite file (no Docker), run the same `DELETE FROM dashboard_users` against your database file with any SQLite client.

To remove a single user by name instead of wiping everyone:

```bash
docker compose -f docker-compose.prod.yaml exec llama-router python -c "import sqlite3; c=sqlite3.connect('/app/data/llama_router.db'); c.execute('DELETE FROM dashboard_users WHERE username = ?', ('myuser',)); c.commit(); c.close()"
docker compose -f docker-compose.prod.yaml restart llama-router
```

### Debugging from inside the container

The production image carries no network tools (no ping, dig, nc, curl or wget), to keep its attack surface small. Python is there, so a quick check of whether the router can reach a backend works:

```bash
docker compose -f docker-compose.prod.yaml exec llama-router python -c "import socket; print(socket.getaddrinfo('gpu-server.local', None)[0][4])"
docker compose -f docker-compose.prod.yaml exec llama-router python -c "import socket; socket.create_connection(('192.168.1.100', 11434), timeout=3); print('open')"
docker compose -f docker-compose.prod.yaml exec llama-router python -c "import urllib.request; print(urllib.request.urlopen('http://192.168.1.100:11434/api/version', timeout=3).read().decode())"
```

For anything more, attach a throwaway debugging container to the router's network namespace, e.g. `docker run --rm -it --network container:<router-container> nicolaka/netshoot`. The development image (`docker compose up`) still includes ping, dig, nc, curl, wget, ip and traceroute.

## Development

### With Docker

Nothing but Docker is needed. The development compose file runs the router from your working tree:

```bash
cp .env.example .env      # optional
docker compose up --build
docker compose -f docker-compose.test.yaml run --rm test
docker compose -f docker-compose.lint.yaml run --rm lint
docker compose -f docker-compose.lint.yaml run --rm secrets   # scan git history
```

### With uv

```bash
uv sync
uv run llama-router
uv run pytest
uvx --python 3.14 pre-commit run --all-files
uvx --python 3.14 pre-commit install     # run the same checks on every commit
```

### With pip

```bash
python3.14 -m venv .venv && . .venv/bin/activate
pip install -e . --group dev
pytest
```

Linting (ruff, mypy, yamllint, actionlint, hadolint, gitleaks and more) runs through pre-commit, configured in `.pre-commit-config.yaml`; CI runs the same hooks.

### Tests

Tests use a copy of a migrated SQLite file. `pytest -n auto` runs them in parallel, as CI does. To run them against PostgreSQL, MySQL or MariaDB instead, point them at a throwaway database (one at a time, without `-n`). Its tables are emptied before every test:

```bash
LLAMA_ROUTER_TEST_DATABASE_URL=mysql+asyncmy://root:pw@127.0.0.1:3306/lr pytest --no-cov
```

CI runs the whole suite against PostgreSQL and MySQL as well as SQLite.

## License

[MIT](LICENSE)
