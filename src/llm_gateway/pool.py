"""Proactive multi-key and multi-model quota pool with sliding-window RPM/TPM and daily RPD."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Deque, Dict, List, Optional, Set, Tuple

from .config import GatewaySettings, KeyConfig, ModelQuotaSpec, TIER_FALLBACKS, infer_model_spec
from .storage import AuditStorage, utc_day_str


class NoAvailableSlotError(RuntimeError):
    """Raised when all key/model slots are disabled, daily-exhausted, or cooling down."""


def _next_utc_midnight_ts() -> float:
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    return nxt.timestamp()


@dataclass
class SlotState:
    key: KeyConfig
    spec: ModelQuotaSpec
    recent_requests: Deque[Tuple[float, int]] = field(default_factory=deque)
    daily_requests: int = 0
    daily_tokens: int = 0
    cooldown_until: float = 0.0
    disabled_reason: Optional[str] = None
    last_used_mono: float = 0.0

    def prune_window(self, now_mono: float) -> Tuple[int, int]:
        cutoff = now_mono - 60.0
        while self.recent_requests and self.recent_requests[0][0] < cutoff:
            self.recent_requests.popleft()
        return len(self.recent_requests), sum(tok for _, tok in self.recent_requests)


class KeyModelPool:
    """Thread/async-safe scheduler rotating across (key_alias, model_id) slots."""

    def __init__(self, settings: GatewaySettings, storage: AuditStorage) -> None:
        self.settings = settings
        self.storage = storage
        self._lock = asyncio.Lock()
        self._current_day = utc_day_str()
        self._slots: Dict[Tuple[str, str], SlotState] = {}

        usage_map = storage.get_daily_usage_map(self._current_day)
        for key in settings.keys:
            for model_id, spec in settings.model_specs.items():
                saved = usage_map.get((key.alias, model_id), {})
                self._slots[(key.alias, model_id)] = SlotState(
                    key=key,
                    spec=spec,
                    daily_requests=int(saved.get("requests_used", 0)),
                    daily_tokens=int(saved.get("tokens_used", 0)),
                    cooldown_until=float(saved.get("cooldown_until_ts", 0.0)),
                    disabled_reason=saved.get("disabled_reason"),
                )

    def _roll_day_if_needed(self) -> None:
        today = utc_day_str()
        if today != self._current_day:
            self._current_day = today
            now_wall = time.time()
            for slot in self._slots.values():
                slot.daily_requests = 0
                slot.daily_tokens = 0
                if slot.cooldown_until <= now_wall:
                    slot.cooldown_until = 0.0
                if slot.disabled_reason and "auth" not in slot.disabled_reason.lower():
                    slot.disabled_reason = None

    def _ensure_model_slots(self, model_id: str, tier: str) -> None:
        if any(mid == model_id for _, mid in self._slots):
            return
        spec = infer_model_spec(model_id, tier)
        usage_map = self.storage.get_daily_usage_map(self._current_day)
        for key in self.settings.keys:
            saved = usage_map.get((key.alias, model_id), {})
            self._slots[(key.alias, model_id)] = SlotState(
                key=key,
                spec=spec,
                daily_requests=int(saved.get("requests_used", 0)),
                daily_tokens=int(saved.get("tokens_used", 0)),
                cooldown_until=float(saved.get("cooldown_until_ts", 0.0)),
                disabled_reason=saved.get("disabled_reason"),
            )

    def _candidate_models(
        self,
        tier: str,
        model_id: Optional[str],
        allow_fallback: bool,
    ) -> List[Tuple[int, int, str]]:
        """Returns [(tier_rank, model_rank, model_id), ...]."""
        candidates: List[Tuple[int, int, str]] = []
        seen = set()
        if model_id:
            self._ensure_model_slots(model_id, tier)
            candidates.append((0, 0, model_id))
            seen.add(model_id)
            if not allow_fallback:
                return candidates

        tiers_to_try = [tier]
        if allow_fallback:
            for fb in TIER_FALLBACKS.get(tier, []):
                if fb not in tiers_to_try:
                    tiers_to_try.append(fb)

        for t_rank, t_name in enumerate(tiers_to_try):
            for m_rank, mid in enumerate(self.settings.tier_models.get(t_name, [])):
                if mid not in seen:
                    self._ensure_model_slots(mid, t_name)
                    candidates.append((t_rank, m_rank, mid))
                    seen.add(mid)
        return candidates

    async def acquire(
        self,
        *,
        tier: str = "triage",
        model_id: Optional[str] = None,
        est_tokens: int = 1000,
        excluded_slots: Optional[Set[Tuple[str, str]]] = None,
        allow_fallback: bool = True,
        max_wait_s: float = 20.0,
    ) -> SlotState:
        if not self.settings.keys:
            raise NoAvailableSlotError("No GEMINI_API_KEYS configured in gateway settings.")

        excluded = excluded_slots or set()
        deadline = time.monotonic() + max_wait_s

        while True:
            wait_needed: Optional[float] = None
            async with self._lock:
                self._roll_day_if_needed()
                now_wall = time.time()
                now_mono = time.monotonic()
                candidates = self._candidate_models(tier, model_id, allow_fallback)

                ready: List[Tuple[Tuple[int, int, float, float], SlotState]] = []
                min_wait = float("inf")

                for t_rank, m_rank, mid in candidates:
                    for key in self.settings.keys:
                        slot_id = (key.alias, mid)
                        if slot_id in excluded:
                            continue
                        slot = self._slots[slot_id]
                        if slot.disabled_reason:
                            continue
                        if slot.daily_requests >= slot.spec.rpd:
                            continue
                        # Never send a prompt that cannot fit inside a single minute TPM budget
                        if est_tokens > slot.spec.tpm:
                            continue
                        if now_wall < slot.cooldown_until:
                            min_wait = min(min_wait, slot.cooldown_until - now_wall)
                            continue

                        rpm_used, tpm_used = slot.prune_window(now_mono)
                        if rpm_used >= slot.spec.rpm:
                            oldest = slot.recent_requests[0][0]
                            min_wait = min(min_wait, max(0.25, (oldest + 60.0) - now_mono))
                            continue
                        if rpm_used > 0 and (tpm_used + est_tokens) > slot.spec.tpm:
                            oldest = slot.recent_requests[0][0]
                            min_wait = min(min_wait, max(0.25, (oldest + 60.0) - now_mono))
                            continue

                        rpm_ratio = rpm_used / max(1, slot.spec.rpm)
                        tpm_ratio = tpm_used / max(1, slot.spec.tpm)
                        score = (t_rank, m_rank, rpm_ratio + tpm_ratio, slot.last_used_mono)
                        ready.append((score, slot))

                if ready:
                    ready.sort(key=lambda pair: pair[0])
                    chosen = ready[0][1]
                    chosen.recent_requests.append((now_mono, est_tokens))
                    chosen.last_used_mono = now_mono
                    return chosen

                if min_wait < float("inf"):
                    remaining = deadline - now_mono
                    if remaining > 0.1 and min_wait <= remaining:
                        wait_needed = min(min_wait, 10.0)

            if wait_needed is not None:
                await asyncio.sleep(wait_needed)
                continue

            raise NoAvailableSlotError(
                f"No available key/model slot for tier={tier}, model_id={model_id} (est_tokens={est_tokens})."
            )

    async def record_completion(
        self,
        slot: SlotState,
        *,
        actual_tokens: int,
        success: bool,
    ) -> None:
        async with self._lock:
            self._roll_day_if_needed()
            if slot.recent_requests and actual_tokens > 0:
                ts, _ = slot.recent_requests[-1]
                slot.recent_requests[-1] = (ts, actual_tokens)
            slot.daily_requests += 1
            slot.daily_tokens += max(0, actual_tokens)

        self.storage.increment_usage(
            slot.key.alias,
            slot.spec.model_id,
            requests_delta=1,
            tokens_delta=max(0, actual_tokens),
        )

    async def mark_rate_limited(
        self,
        slot: SlotState,
        *,
        retry_after_s: Optional[float] = None,
        is_daily_exhausted: bool = False,
    ) -> None:
        async with self._lock:
            now_wall = time.time()
            if is_daily_exhausted:
                until = _next_utc_midnight_ts()
                slot.daily_requests = max(slot.daily_requests, slot.spec.rpd)
            else:
                delay = max(5.0, min(retry_after_s if retry_after_s is not None else 65.0, 300.0))
                until = now_wall + delay
            slot.cooldown_until = max(slot.cooldown_until, until)
        self.storage.set_cooldown(slot.key.alias, slot.spec.model_id, slot.cooldown_until)

    async def mark_auth_failed(self, key_alias: str, reason: str) -> None:
        async with self._lock:
            for (k_alias, _mid), slot in self._slots.items():
                if k_alias == key_alias:
                    slot.disabled_reason = f"auth: {reason}"
        for (k_alias, mid) in list(self._slots.keys()):
            if k_alias == key_alias:
                self.storage.disable_slot(k_alias, mid, f"auth: {reason}")

    async def mark_model_unsupported(self, key_alias: str, model_id: str, reason: str) -> None:
        async with self._lock:
            slot = self._slots.get((key_alias, model_id))
            if slot:
                slot.disabled_reason = f"unsupported: {reason}"
        self.storage.disable_slot(key_alias, model_id, f"unsupported: {reason}")

    def snapshot_slots(self) -> List[Dict]:
        now_wall = time.time()
        now_mono = time.monotonic()
        rows = []
        for slot in self._slots.values():
            rpm_used, tpm_used = slot.prune_window(now_mono)
            rows.append(
                {
                    "key_alias": slot.key.alias,
                    "key_masked": slot.key.masked,
                    "model_id": slot.spec.model_id,
                    "tier": slot.spec.tier,
                    "rpm_used": rpm_used,
                    "rpm_limit": slot.spec.rpm,
                    "tpm_used": tpm_used,
                    "tpm_limit": slot.spec.tpm,
                    "daily_requests": slot.daily_requests,
                    "rpd_limit": slot.spec.rpd,
                    "cooling_down_s": round(max(0.0, slot.cooldown_until - now_wall), 1),
                    "disabled_reason": slot.disabled_reason,
                }
            )
        return rows
