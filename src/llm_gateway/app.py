"""FastAPI application exposing routed LLM generation, batch concurrency, stats, and audit history."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .config import GatewaySettings
from .client import GatewayRequestError, GeminiGatewayClient


class GenerateRequest(BaseModel):
    prompt: str
    system_instruction: Optional[str] = None
    tier: str = Field(default="triage", pattern="^(triage|high_volume|judge)$")
    model_id: Optional[str] = None
    response_schema: Optional[Dict[str, Any]] = None
    expect_json: bool = True
    temperature: float = 0.1
    max_output_tokens: int = 4096
    job_tag: str = "default"
    allow_fallback: bool = True
    max_attempts: int = Field(default=10, ge=1, le=10)


class BatchItemRequest(BaseModel):
    item_id: Optional[str] = None
    prompt: str
    system_instruction: Optional[str] = None
    tier: str = Field(default="triage", pattern="^(triage|high_volume|judge)$")
    model_id: Optional[str] = None
    response_schema: Optional[Dict[str, Any]] = None
    expect_json: bool = True
    temperature: float = 0.1
    max_output_tokens: int = 4096
    job_tag: str = "batch"
    allow_fallback: bool = True


class BatchGenerateRequest(BaseModel):
    items: List[BatchItemRequest]
    concurrency: int = Field(default=10, ge=1, le=32)


def create_app(
    settings: Optional[GatewaySettings] = None,
    transport: Any = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cfg = settings or GatewaySettings.from_env()
        gw = GeminiGatewayClient(cfg, transport=transport)
        application.state.gateway = gw
        try:
            yield
        finally:
            await gw.aclose()

    application = FastAPI(
        title="llm-key-gateway",
        version="0.1.0",
        description="Multi-key & multi-tier Gemini/Gemma LLM router with SQLite audit logging.",
        lifespan=lifespan,
    )

    @application.get("/health")
    async def health() -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        slots = gw.pool.snapshot_slots()
        active = sum(1 for s in slots if not s["disabled_reason"])
        return {
            "status": "ok",
            "keys_configured": len(gw.settings.keys),
            "total_slots": len(slots),
            "active_slots": active,
        }

    @application.get("/v1/models")
    async def models(live: bool = False) -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        out: Dict[str, Any] = {
            "tiers": gw.settings.tier_models,
            "specs": {
                k: {
                    "tier": v.tier,
                    "rpm": v.rpm,
                    "tpm": v.tpm,
                    "rpd": v.rpd,
                    "supports_response_schema": v.supports_response_schema,
                    "supports_system_instruction": v.supports_system_instruction,
                }
                for k, v in gw.settings.model_specs.items()
            },
        }
        if live:
            out["discovered"] = await gw.discover_models(max_keys=1)
        return out

    @application.get("/v1/stats")
    async def stats() -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        data = gw.storage.get_stats()
        quotas = gw.pool.snapshot_model_quotas()
        data["global_backoff_s"] = quotas[0]["global_backoff_s"] if quotas else 0.0
        data["quota_summary_by_model"] = quotas
        data["live_slots"] = gw.pool.snapshot_slots()
        return data

    @application.get("/v1/history")
    async def history(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        job_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        rows = gw.storage.get_history(limit=limit, offset=offset, job_tag=job_tag)
        return {"count": len(rows), "items": rows}

    @application.post("/v1/generate")
    async def generate(req: GenerateRequest) -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        try:
            return await gw.generate(
                prompt=req.prompt,
                system_instruction=req.system_instruction,
                tier=req.tier,
                model_id=req.model_id,
                response_schema=req.response_schema,
                expect_json=req.expect_json,
                temperature=req.temperature,
                max_output_tokens=req.max_output_tokens,
                job_tag=req.job_tag,
                allow_fallback=req.allow_fallback,
                max_attempts=req.max_attempts,
            )
        except GatewayRequestError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/v1/generate/batch")
    async def generate_batch(req: BatchGenerateRequest) -> Dict[str, Any]:
        gw: GeminiGatewayClient = application.state.gateway
        sem = asyncio.Semaphore(req.concurrency)

        async def _run_one(idx: int, item: BatchItemRequest) -> Dict[str, Any]:
            async with sem:
                try:
                    res = await gw.generate(
                        prompt=item.prompt,
                        system_instruction=item.system_instruction,
                        tier=item.tier,
                        model_id=item.model_id,
                        response_schema=item.response_schema,
                        expect_json=item.expect_json,
                        temperature=item.temperature,
                        max_output_tokens=item.max_output_tokens,
                        job_tag=item.job_tag,
                        allow_fallback=item.allow_fallback,
                    )
                    res["item_id"] = item.item_id or str(idx)
                    return res
                except GatewayRequestError as exc:
                    return {
                        "ok": False,
                        "item_id": item.item_id or str(idx),
                        "error": str(exc),
                    }

        results = await asyncio.gather(*[_run_one(i, item) for i, item in enumerate(req.items)])
        ok_count = sum(1 for r in results if r.get("ok"))
        return {
            "ok_count": ok_count,
            "error_count": len(results) - ok_count,
            "results": results,
        }

    return application


app = create_app()
