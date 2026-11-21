# llm-key-gateway

Open-source FastAPI multi-key & multi-tier Gemini/Gemma LLM router with SQLite audit logging, proactive RPM/TPM/RPD limiting, and native support for Google AI Studio `AQ.` keys via `x-goog-api-key`.

## Features

- **Native `AQ.` & `AIza` Support:** Sends API keys via the `x-goog-api-key` header on `https://generativelanguage.googleapis.com/v1beta` (never in URL query parameters).
- **Proactive Multi-Key & Multi-Model Rotation:** Tracks sliding 60-second RPM/TPM windows plus SQLite-persisted daily RPD counts across every `(key_alias, model_id)` slot.
- **Tiered Cascade Routing (`triage`, `high_volume`, `judge`):** Balances load across keys in parallel and falls back automatically on `429` / `503` / `5xx` cooldowns, permanently disabling keys only on `401`/`403` auth rejection.
- **Zero-Secret Audit Trail:** Logs masked key aliases (`AQ.Ab8...oXw`), model IDs, token counts, latency, retries, and errors in SQLite WAL (`data/gateway_audit.db`).

## Quickstart

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEYS
make install
make discover
make test
make serve
```

## HTTP API

- `GET /health` — Service health, configured keys count, active slots count.
- `GET /v1/models` — Configured tier lists and live model specs.
- `GET /v1/stats` — Daily requests, tokens, cooldowns, and errors by key and model.
- `GET /v1/history?limit=50&job_tag=...` — Paginated audit history.
- `POST /v1/generate` — Single routed generation request.
- `POST /v1/generate/batch` — Concurrent batch execution across the rotated pool.
