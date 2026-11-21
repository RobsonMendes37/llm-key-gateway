"""Unit & integration tests for llm-key-gateway (mocked HTTP transport, zero network calls)."""

from __future__ import annotations

import json
import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.client import GeminiGatewayClient, extract_json_payload
from llm_gateway.config import GatewaySettings, parse_api_keys


def _make_settings(tmp_path, raw_keys: str = "AQ.Ab8RN6TESTKEY00001,AQ.Ab8RN6TESTKEY00002"):
    keys = parse_api_keys(raw_keys)
    from llm_gateway.config import DEFAULT_MODEL_SPECS, DEFAULT_TIER_MODELS

    return GatewaySettings(
        keys=keys,
        host="127.0.0.1",
        port=8100,
        db_path=tmp_path / "audit.db",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        tier_models={k: list(v) for k, v in DEFAULT_TIER_MODELS.items()},
        model_specs=dict(DEFAULT_MODEL_SPECS),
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
        assert st.json()["summary"]["ok_calls"] == 2

        hist = client.get("/v1/history?job_tag=pilot")
        assert hist.status_code == 200
        assert hist.json()["count"] == 2


def test_extract_json_payload_edge_cases():
    assert extract_json_payload('[{"a": 1}]') == [{"a": 1}]
    assert extract_json_payload('Texto antes ```json\n{"x": 2}\n``` fim') == {"x": 2}
    with pytest.raises(ValueError):
        extract_json_payload("sem json nenhum")
