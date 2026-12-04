"""Unit & integration tests for llm-key-gateway (mocked HTTP transport, zero network calls)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.client import GeminiGatewayClient, extract_json_payload
from llm_gateway.config import DEFAULT_MODEL_SPECS, DEFAULT_TIER_MODELS, GatewaySettings, ModelQuotaSpec, parse_api_keys


def _make_settings(
    tmp_path,
    raw_keys: str = "AQ.Ab8RN6TESTKEY00001,AQ.Ab8RN6TESTKEY00002",
    *,
    max_concurrent_per_key: int = 1,
    pacing_safety_factor: float = 0.0,
    global_min_interval_s: float = 0.0,
):
    keys = parse_api_keys(raw_keys)
    return GatewaySettings(
        keys=keys,
        host="127.0.0.1",
        port=8100,
        db_path=tmp_path / "audit.db",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        tier_models={k: list(v) for k, v in DEFAULT_TIER_MODELS.items()},
        model_specs=dict(DEFAULT_MODEL_SPECS),
        max_concurrent_per_key=max_concurrent_per_key,
        pacing_safety_factor=pacing_safety_factor,
        global_min_interval_s=global_min_interval_s,
    )


async def test_rotation_on_429_and_aq_header_security(tmp_path):
    """Verifies AQ key goes in x-goog-api-key header (never URL) and 429 rotates cleanly to key_02."""
    seen_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert "key=" not in str(request.url)
        api_key = request.headers.get("x-goog-api-key")
        seen_calls.append((api_key, str(request.url)))
        if api_key == "AQ.Ab8RN6TESTKEY00001":
            return httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true, "role": "ALVO"}'}]}}],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12, "totalTokenCount": 52},
            },
        )

    settings = _make_settings(tmp_path)
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await gw.generate(prompt="Classifique CNPJ X", tier="triage", job_tag="test-rot")
        assert res["ok"] is True
        assert res["key_alias"] == "key_02"
        assert res["parsed_json"] == {"ok": True, "role": "ALVO"}
        assert len(seen_calls) == 2

        stats = gw.storage.get_stats()
        assert stats["summary"]["total_calls"] == 2
        assert stats["summary"]["rate_limited_calls"] == 1
        assert stats["summary"]["ok_calls"] == 1

        hist_raw = json.dumps(gw.storage.get_history(limit=10))
        assert "AQ.Ab8RN6TESTKEY00001" not in hist_raw
        assert "AQ.Ab8RN6TESTKEY00002" not in hist_raw
    finally:
        await gw.aclose()


async def test_401_disables_bad_key_and_rotates(tmp_path):
    """A 401 auth failure disables all slots for the invalid key and succeeds on key_02."""
    calls_per_key = {}

    def handler(request: httpx.Request) -> httpx.Response:
        api_key = request.headers.get("x-goog-api-key")
        calls_per_key[api_key] = calls_per_key.get(api_key, 0) + 1
        if api_key == "AQ.Ab8RN6BADKEY000001":
            return httpx.Response(401, json={"error": {"message": "API_KEY_INVALID"}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"verdict": "confirmed"}'}]}}],
                "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 8, "totalTokenCount": 38},
            },
        )

    settings = _make_settings(tmp_path, "AQ.Ab8RN6BADKEY000001,AQ.Ab8RN6GOODKEY00002")
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        r1 = await gw.generate(prompt="Test 1", tier="judge")
        r2 = await gw.generate(prompt="Test 2", tier="judge")
        assert r1["key_alias"] == "key_02"
        assert r2["key_alias"] == "key_02"
        # Bad key should only be hit once before all its slots are disabled
        assert calls_per_key["AQ.Ab8RN6BADKEY000001"] == 1
    finally:
        await gw.aclose()


async def test_gemma_fence_extraction_and_no_schema_flag(tmp_path):
    """High-volume Gemma models fold system_instruction into prompt and strip JSON markdown fences."""
    captured_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": 'Aqui está a resposta:\n```json\n{"status": "gemma_ok"}\n```'}
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 15, "totalTokenCount": 40},
            },
        )

    settings = _make_settings(tmp_path, "AQ.Ab8RN6GEMMAKEY0001")
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await gw.generate(
            prompt="Classifique entidade",
            system_instruction="Seja rigoroso.",
            tier="high_volume",
            expect_json=True,
        )
        assert res["model_id"].startswith("gemma-")
        assert res["parsed_json"] == {"status": "gemma_ok"}
        assert "systemInstruction" not in captured_bodies[0]
        assert "responseSchema" not in captured_bodies[0]["generationConfig"]
    finally:
        await gw.aclose()


async def test_per_key_concurrency_one_and_parallel_across_keys(tmp_path):
    """Ensures at most 1 in-flight call per key while allowing 2 keys to execute in parallel."""
    active_by_key = {}
    peak_by_key = {}
    global_active = 0
    global_peak = 0

    class AsyncMockTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal global_active, global_peak
            api_key = request.headers.get("x-goog-api-key") or ""
            active_by_key[api_key] = active_by_key.get(api_key, 0) + 1
            peak_by_key[api_key] = max(peak_by_key.get(api_key, 0), active_by_key[api_key])
            global_active += 1
            global_peak = max(global_peak, global_active)
            try:
                await asyncio.sleep(0.12)
                return httpx.Response(
                    200,
                    json={
                        "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
                    },
                )
            finally:
                global_active -= 1
                active_by_key[api_key] -= 1

    settings = _make_settings(tmp_path, max_concurrent_per_key=1, pacing_safety_factor=0.0)
    gw = GeminiGatewayClient(settings, transport=AsyncMockTransport())
    try:
        results = await asyncio.gather(
            *[gw.generate(prompt=f"P{i}", tier="triage") for i in range(4)]
        )
        assert all(r["ok"] for r in results)
        assert max(peak_by_key.values()) == 1
        assert global_peak == 2
    finally:
        await gw.aclose()


async def test_strict_round_robin_and_rpm_pacing(tmp_path):
    """Enforces alternating round-robin across keys and per-slot RPM pacing interval."""
    key_sequence = []

    def handler(request: httpx.Request) -> httpx.Response:
        key_sequence.append(request.headers.get("x-goog-api-key"))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"rr": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "totalTokenCount": 14},
            },
        )

    settings = _make_settings(tmp_path, pacing_safety_factor=1.0)
    settings.tier_models["triage"] = ["gemini-3.5-flash-lite"]
    settings.model_specs = {
        "gemini-3.5-flash-lite": ModelQuotaSpec("gemini-3.5-flash-lite", "triage", 300, 250_000, 500, True, True)
    }
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        t0 = time.monotonic()
        for i in range(4):
            await gw.generate(prompt=f"RR {i}", tier="triage", allow_fallback=False)
        elapsed = time.monotonic() - t0
        assert key_sequence == [
            "AQ.Ab8RN6TESTKEY00001",
            "AQ.Ab8RN6TESTKEY00002",
            "AQ.Ab8RN6TESTKEY00001",
            "AQ.Ab8RN6TESTKEY00002",
        ]
        # 2 calls per slot with rpm=300 (0.2s min_interval) takes >= 0.18s across slots
        assert elapsed >= 0.18
    finally:
        await gw.aclose()


async def test_503_model_degraded_rotates_immediately_to_next_model(tmp_path):
    """A 503 on the primary judge model marks it degraded and switches straight to the secondary judge model."""
    tried = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        tried.append(url)
        if "gemini-3.1-flash-lite" in url:
            return httpx.Response(
                503,
                json={"error": {"code": 503, "message": "This model is currently experiencing high demand."}},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"mantem_alvo": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 6, "totalTokenCount": 21},
            },
        )

    settings = _make_settings(tmp_path, pacing_safety_factor=0.0)
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await gw.generate(prompt="Judge target", tier="judge")
        assert res["ok"] is True
        assert res["model_id"] == "gemini-3.5-flash-lite"
        assert len(tried) == 2
        assert sum(1 for u in tried if "gemini-3.1-flash-lite" in u) == 1
    finally:
        await gw.aclose()


async def test_shared_429_triggers_model_and_global_backoff(tmp_path):
    """2 distinct keys returning 429 on one model degrades it immediately; 2 models returning 429 trigger global backoff."""
    tried = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        key = request.headers.get("x-goog-api-key")
        tried.append((key, url))
        if "gemini-3.1-flash-lite" in url:
            return httpx.Response(429, json={"error": {"code": 429, "message": "Resource exhausted"}})
        if "gemini-3.5-flash-lite" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": '{"mantem_alvo": true}'}]}}],
                    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "totalTokenCount": 16},
                },
            )
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]})

    settings = _make_settings(
        tmp_path,
        "AQ.Ab8RN6TESTKEY00001,AQ.Ab8RN6TESTKEY00002,AQ.Ab8RN6TESTKEY00003",
        pacing_safety_factor=0.0,
        global_min_interval_s=0.0,
    )
    gw = GeminiGatewayClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await gw.generate(prompt="Judge 429 test", tier="judge")
        assert res["ok"] is True
        assert res["model_id"] == "gemini-3.5-flash-lite"
        # key_01 and key_02 hit 429 on 3.1-flash-lite, degrading it BEFORE key_03 is wasted
        first_model_calls = [k for k, u in tried if "gemini-3.1-flash-lite" in u]
        assert len(first_model_calls) == 2

        # Simulate a second distinct model hitting 429 within 20s -> triggers _global_backoff_until
        slot_other = gw.pool._slots[("key_01", "gemini-3.5-flash-lite")]
        await gw.pool.mark_rate_limited(slot_other, retry_after_s=15.0)
        quotas = gw.pool.snapshot_model_quotas()
        assert quotas[0]["global_backoff_s"] > 0.0
    finally:
        await gw.aclose()


def test_fastapi_batch_and_stats_endpoints(tmp_path):
    """End-to-end TestClient test for /health, /v1/generate/batch, /v1/stats, and /v1/history."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"classified": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5, "totalTokenCount": 25},
            },
        )

    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["keys_configured"] == 2

        batch_resp = client.post(
            "/v1/generate/batch",
            json={
                "concurrency": 2,
                "items": [
                    {"item_id": "a", "prompt": "p1", "tier": "triage", "job_tag": "pilot"},
                    {"item_id": "b", "prompt": "p2", "tier": "triage", "job_tag": "pilot"},
                ],
            },
        )
        assert batch_resp.status_code == 200
        bdata = batch_resp.json()
        assert bdata["ok_count"] == 2
        assert bdata["error_count"] == 0

        st = client.get("/v1/stats")
        assert st.status_code == 200
        sdata = st.json()
        assert sdata["summary"]["ok_calls"] == 2
        assert "quota_summary_by_model" in sdata
        assert len(sdata["quota_summary_by_model"]) >= 1
        first_slot = sdata["live_slots"][0]
        assert "rpm_remaining" in first_slot
        assert "tpm_remaining" in first_slot
        assert "rpd_remaining" in first_slot
        assert "in_flight" in first_slot

        hist = client.get("/v1/history?job_tag=pilot")
        assert hist.status_code == 200
        assert hist.json()["count"] == 2


def test_extract_json_payload_edge_cases():
    assert extract_json_payload('[{"a": 1}]') == [{"a": 1}]
    assert extract_json_payload('Texto antes ```json\n{"x": 2}\n``` fim') == {"x": 2}
    with pytest.raises(ValueError):
        extract_json_payload("sem json nenhum")


def test_gateway_timeout_defaults_and_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEYS", "AQ.Ab8RN6TESTKEY00001")
    monkeypatch.delenv("GATEWAY_JUDGE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("GATEWAY_TRIAGE_TIMEOUT_S", raising=False)
    monkeypatch.setenv("GATEWAY_DB_PATH", str(tmp_path / "gw_default.db"))
    cfg_default = GatewaySettings.from_env(env_file=tmp_path / "missing.env")
    assert cfg_default.judge_timeout_s == 120.0
    assert cfg_default.triage_timeout_s == 60.0

    monkeypatch.setenv("GATEWAY_JUDGE_TIMEOUT_S", "150")
    monkeypatch.setenv("GATEWAY_TRIAGE_TIMEOUT_S", "75")
    cfg_custom = GatewaySettings.from_env(env_file=tmp_path / "missing.env")
    assert cfg_custom.judge_timeout_s == 150.0
    assert cfg_custom.triage_timeout_s == 75.0
