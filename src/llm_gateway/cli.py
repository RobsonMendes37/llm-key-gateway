"""CLI entrypoint for llm-key-gateway."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from .client import GeminiGatewayClient
from .config import GatewaySettings
from .storage import AuditStorage


def main() -> None:
    parser = argparse.ArgumentParser(prog="llm-gateway", description="Multi-key Gemini/Gemma LLM Router CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover-models", help="Check keys and discover supported generateContent model IDs")
    p_disc.add_argument("--max-keys", type=int, default=None, help="Limit number of keys checked")

    p_serve = sub.add_parser("serve", help="Run FastAPI gateway HTTP server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    sub.add_parser("stats", help="Print SQLite usage stats by key and model")

    p_hist = sub.add_parser("history", help="Print recent audit log entries")
    p_hist.add_argument("--limit", type=int, default=20)
    p_hist.add_argument("--job-tag", default=None)

    p_smoke = sub.add_parser("smoke-test", help="Run 1 live JSON test call against configured tier")
    p_smoke.add_argument("--tier", default="triage", choices=["triage", "high_volume", "judge"])
    p_smoke.add_argument("--model-id", default=None)

    args = parser.parse_args()
    settings = GatewaySettings.from_env()

    if args.command == "discover-models":
        async def _run():
            client = GeminiGatewayClient(settings)
            try:
                res = await client.discover_models(max_keys=args.max_keys)
                print(json.dumps(res, indent=2, ensure_ascii=False))
            finally:
                await client.aclose()

        asyncio.run(_run())
    elif args.command == "serve":
        uvicorn.run(
            "llm_gateway.app:app",
            host=args.host or settings.host,
            port=args.port or settings.port,
        )
    elif args.command == "stats":
        st = AuditStorage(settings.db_path)
        try:
            print(json.dumps(st.get_stats(), indent=2, ensure_ascii=False))
        finally:
            st.close()
    elif args.command == "history":
        st = AuditStorage(settings.db_path)
        try:
            print(json.dumps(st.get_history(limit=args.limit, job_tag=args.job_tag), indent=2, ensure_ascii=False))
        finally:
            st.close()
    elif args.command == "smoke-test":
        async def _run_smoke():
            client = GeminiGatewayClient(settings)
            try:
                res = await client.generate(
                    prompt='Retorne JSON {"status": "ok", "engine": "cgu-tcc"}',
                    tier=args.tier,
                    model_id=args.model_id,
                    expect_json=True,
                    job_tag="cli-smoke-test",
                )
                print(json.dumps(res, indent=2, ensure_ascii=False))
            finally:
                await client.aclose()

        asyncio.run(_run_smoke())


if __name__ == "__main__":
    main()
