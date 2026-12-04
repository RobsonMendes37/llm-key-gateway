"""Async Google AI Studio Gemini/Gemma HTTP client with AQ key header auth and JSON parsing."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from .config import GatewaySettings
from .pool import KeyModelPool, NoAvailableSlotError, SlotState
from .storage import AuditStorage

_RE_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def estimate_tokens(prompt: str, system_instruction: Optional[str] = None) -> int:
    total_chars = len(prompt or "") + len(system_instruction or "")
    return max(64, total_chars // 3)


def extract_json_payload(raw_text: str) -> Any:
    """Extracts a JSON object or array from raw model text, stripping markdown fences if present."""
    clean = (raw_text or "").strip()
    if not clean:
        raise ValueError("Empty model response when expecting JSON")

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    m_fence = _RE_JSON_FENCE.search(clean)
    if m_fence:
        candidate = m_fence.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            clean = candidate

    # Try scanning from first '{' or '[' to matching last '}' or ']'
    start_obj = clean.find("{")
    start_arr = clean.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if not starts:
        raise ValueError(f"No JSON delimiters found in output: {clean[:200]}")

    start = min(starts)
    open_ch = clean[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = clean.rfind(close_ch)
    if end <= start:
        raise ValueError(f"Unclosed JSON delimiters in output: {clean[:200]}")

    return json.loads(clean[start : end + 1])


class GatewayRequestError(RuntimeError):
    """Raised when a routed generation request fails after exhausting available retries."""


class GeminiGatewayClient:
    """Async Gemini/Gemma gateway client with key/model rotation and SQLite audit logging."""

    def __init__(
        self,
        settings: GatewaySettings,
        storage: Optional[AuditStorage] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or AuditStorage(settings.db_path)
        self.pool = KeyModelPool(settings, self.storage)
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(max(130.0, settings.judge_timeout_s + 10.0), connect=15.0),
            limits=httpx.Limits(max_connections=60, max_keepalive_connections=30),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()
        self.storage.close()

    async def discover_models(self, max_keys: Optional[int] = None) -> Dict[str, Any]:
        """Queries Google AI Studio GET /v1beta/models using x-goog-api-key across keys."""
        keys_to_check = self.settings.keys[:max_keys] if max_keys else self.settings.keys
        per_key: Dict[str, Any] = {}
        all_models: Set[str] = set()

        for key in keys_to_check:
            url = f"{self.settings.base_url}/models?pageSize=200"
            try:
                resp = await self._http.get(url, headers={"x-goog-api-key": key.secret})
                if resp.status_code == 200:
                    data = resp.json()
                    models = []
                    for item in data.get("models", []):
                        methods = item.get("supportedGenerationMethods") or []
                        name = str(item.get("name") or "")
                        mid = name.removeprefix("models/")
                        if "generateContent" in methods and mid:
                            models.append(mid)
                            all_models.add(mid)
                    per_key[key.alias] = {
                        "masked": key.masked,
                        "status": 200,
                        "generate_content_models": sorted(models),
                    }
                else:
                    per_key[key.alias] = {
                        "masked": key.masked,
                        "status": resp.status_code,
                        "error": resp.text[:300],
                    }
            except Exception as exc:
                per_key[key.alias] = {
                    "masked": key.masked,
                    "status": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        return {
            "keys_checked": len(keys_to_check),
            "unique_models_count": len(all_models),
            "unique_models": sorted(all_models),
            "per_key": per_key,
        }

    def _build_body(
        self,
        *,
        slot: SlotState,
        prompt: str,
        system_instruction: Optional[str],
        response_schema: Optional[Dict[str, Any]],
        expect_json: bool,
        temperature: float,
        max_output_tokens: int,
        force_no_schema: bool = False,
        force_no_sys: bool = False,
        force_no_thinking: bool = False,
    ) -> Dict[str, Any]:
        use_sys = bool(system_instruction and slot.spec.supports_system_instruction and not force_no_sys)
        user_text = prompt
        if system_instruction and not use_sys:
            user_text = f"[INSTRUCOES DO SISTEMA]\n{system_instruction}\n\n[ENTRADA]\n{prompt}"

        if expect_json and (not slot.spec.supports_response_schema or force_no_schema):
            user_text = f"{user_text}\n\nResponda EXCLUSIVAMENTE com JSON valido, sem texto fora do JSON."

        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if slot.spec.tier == "judge" and "flash-lite" not in slot.spec.model_id and not force_no_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 512}
        if expect_json and slot.spec.supports_response_schema and not force_no_schema:
            gen_cfg["responseMimeType"] = "application/json"
            if response_schema:
                gen_cfg["responseSchema"] = response_schema

        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": gen_cfg,
        }
        if use_sys:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        return body

    async def generate(
        self,
        *,
        prompt: str,
        system_instruction: Optional[str] = None,
        tier: str = "triage",
        model_id: Optional[str] = None,
        response_schema: Optional[Dict[str, Any]] = None,
        expect_json: bool = True,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        job_tag: str = "default",
        allow_fallback: bool = True,
        max_attempts: int = 10,
    ) -> Dict[str, Any]:
        payload_hash = hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()[:16]
        est_tokens = estimate_tokens(prompt, system_instruction) + min(1024, max_output_tokens // 4)
        excluded_slots: Set[Tuple[str, str]] = set()
        force_no_schema = False
        force_no_sys = False
        force_no_thinking = False
        last_error = "Unknown error"

        for attempt in range(max_attempts):
            try:
                slot = await self.pool.acquire(
                    tier=tier,
                    model_id=model_id,
                    est_tokens=est_tokens,
                    excluded_slots=excluded_slots,
                    allow_fallback=allow_fallback,
                )
            except NoAvailableSlotError as exc:
                # If exclusions blocked everything in this single request, clear per-request transient exclusions once
                if excluded_slots and attempt < max_attempts - 1:
                    excluded_slots.clear()
                    try:
                        slot = await self.pool.acquire(
                            tier=tier,
                            model_id=model_id,
                            est_tokens=est_tokens,
                            excluded_slots=None,
                            allow_fallback=allow_fallback,
                            max_wait_s=5.0,
                        )
                    except NoAvailableSlotError as inner_exc:
                        raise GatewayRequestError(str(inner_exc)) from inner_exc
                else:
                    raise GatewayRequestError(str(exc)) from exc

            try:
                url = f"{self.settings.base_url}/models/{slot.spec.model_id}:generateContent"
                headers = {
                    "x-goog-api-key": slot.key.secret,
                    "Content-Type": "application/json",
                }
                body = self._build_body(
                    slot=slot,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    expect_json=expect_json,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    force_no_schema=force_no_schema,
                    force_no_sys=force_no_sys,
                    force_no_thinking=force_no_thinking,
                )
                timeout_s = self.settings.judge_timeout_s if slot.spec.tier == "judge" else self.settings.triage_timeout_s
                req_timeout = httpx.Timeout(timeout_s, connect=15.0)

                t0 = time.monotonic()
                try:
                    resp = await self._http.post(url, headers=headers, json=body, timeout=req_timeout)
                    latency_ms = int((time.monotonic() - t0) * 1000)
                except httpx.TimeoutException as exc:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    last_error = f"{type(exc).__name__}: {exc}"
                    # Timed-out Google calls may still count against RPD
                    await self.pool.record_completion(slot, actual_tokens=est_tokens, success=False)
                    self.storage.record_request(
                        job_tag=job_tag,
                        key_alias=slot.key.alias,
                        model_id=slot.spec.model_id,
                        tier=tier,
                        status_code=0,
                        latency_ms=latency_ms,
                        retry_count=attempt,
                        error_type=type(exc).__name__,
                        error_detail=last_error,
                        payload_hash=payload_hash,
                    )
                    await self.pool.mark_transient_overloaded(slot, delay_s=20.0, is_timeout=True)
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue
                except httpx.HTTPError as exc:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    last_error = f"{type(exc).__name__}: {exc}"
                    self.storage.record_request(
                        job_tag=job_tag,
                        key_alias=slot.key.alias,
                        model_id=slot.spec.model_id,
                        tier=tier,
                        status_code=0,
                        latency_ms=latency_ms,
                        retry_count=attempt,
                        error_type=type(exc).__name__,
                        error_detail=last_error,
                        payload_hash=payload_hash,
                    )
                    await self.pool.mark_transient_overloaded(slot, delay_s=10.0)
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code == 200:
                    data = resp.json()
                    usage = data.get("usageMetadata") or {}
                    prompt_tok = int(usage.get("promptTokenCount") or 0)
                    out_tok = int(usage.get("candidatesTokenCount") or 0)
                    tot_tok = int(usage.get("totalTokenCount") or (prompt_tok + out_tok))

                    candidates = data.get("candidates") or []
                    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                    raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()

                    parsed_json = None
                    if expect_json:
                        try:
                            parsed_json = extract_json_payload(raw_text)
                        except ValueError as exc:
                            last_error = f"JSONParseError: {exc}"
                            await self.pool.record_completion(slot, actual_tokens=tot_tok or est_tokens, success=False)
                            self.storage.record_request(
                                job_tag=job_tag,
                                key_alias=slot.key.alias,
                                model_id=slot.spec.model_id,
                                tier=tier,
                                status_code=200,
                                latency_ms=latency_ms,
                                prompt_tokens=prompt_tok,
                                output_tokens=out_tok,
                                total_tokens=tot_tok,
                                retry_count=attempt,
                                error_type="JSONParseError",
                                error_detail=last_error,
                                payload_hash=payload_hash,
                            )
                            excluded_slots.add((slot.key.alias, slot.spec.model_id))
                            continue

                    await self.pool.record_completion(slot, actual_tokens=tot_tok or est_tokens, success=True)
                    self.storage.record_request(
                        job_tag=job_tag,
                        key_alias=slot.key.alias,
                        model_id=slot.spec.model_id,
                        tier=tier,
                        status_code=200,
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        retry_count=attempt,
                        payload_hash=payload_hash,
                    )
                    return {
                        "ok": True,
                        "tier": tier,
                        "model_id": slot.spec.model_id,
                        "key_alias": slot.key.alias,
                        "latency_ms": latency_ms,
                        "retry_count": attempt,
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "output_tokens": out_tok,
                            "total_tokens": tot_tok,
                        },
                        "text": raw_text,
                        "parsed_json": parsed_json,
                    }

                # Error handling (never leak keys in logged messages)
                err_text = resp.text[:400]
                last_error = f"HTTP {resp.status_code} ({slot.spec.model_id}): {err_text}"
                self.storage.record_request(
                    job_tag=job_tag,
                    key_alias=slot.key.alias,
                    model_id=slot.spec.model_id,
                    tier=tier,
                    status_code=resp.status_code,
                    latency_ms=latency_ms,
                    retry_count=attempt,
                    error_type=f"HTTP_{resp.status_code}",
                    error_detail=err_text,
                    payload_hash=payload_hash,
                )

                lower_err = err_text.lower()
                if resp.status_code == 503:
                    await self.pool.mark_transient_overloaded(slot, delay_s=30.0, model_wide=True)
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code == 429:
                    retry_after = None
                    ra_raw = resp.headers.get("Retry-After")
                    if ra_raw:
                        try:
                            retry_after = float(ra_raw)
                        except ValueError:
                            retry_after = None
                    is_daily = (
                        "per day" in lower_err
                        or "perday" in lower_err
                        or "daily" in lower_err
                        or "rpd" in lower_err
                    )
                    await self.pool.mark_rate_limited(slot, retry_after_s=retry_after, is_daily_exhausted=is_daily)
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code == 402:
                    await self.pool.mark_auth_failed(slot.key.alias, "HTTP 402 credits depleted")
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code in (401, 403):
                    if "api_key" in lower_err or "permission" in lower_err or "unauthenticated" in lower_err or "key" in lower_err:
                        await self.pool.mark_auth_failed(slot.key.alias, f"HTTP {resp.status_code}")
                    else:
                        await self.pool.mark_model_unsupported(slot.key.alias, slot.spec.model_id, f"HTTP {resp.status_code}")
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code == 404:
                    await self.pool.mark_model_unsupported(slot.key.alias, slot.spec.model_id, "HTTP 404 model not found")
                    excluded_slots.add((slot.key.alias, slot.spec.model_id))
                    continue

                if resp.status_code == 400 and (
                    "schema" in lower_err or "json" in lower_err or "system" in lower_err or "thinking" in lower_err
                ):
                    if "system" in lower_err:
                        force_no_sys = True
                    if "schema" in lower_err or "mime" in lower_err or "json" in lower_err:
                        force_no_schema = True
                    if "thinking" in lower_err:
                        force_no_thinking = True
                    continue

                excluded_slots.add((slot.key.alias, slot.spec.model_id))
            finally:
                await self.pool.release(slot)

        raise GatewayRequestError(f"Exhausted {max_attempts} attempts: {last_error}")
