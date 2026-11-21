"""Proactive multi-key and multi-model quota pool with sliding-window RPM/TPM, daily RPD, per-key serialization, and strict round-robin."""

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
    """Thread/async-safe scheduler enforcing per-key concurrency limits, round-robin, and RPM/TPM/RPD pacing."""

    def __init__(self, settings: GatewaySettings, storage: AuditStorage) -> None:
        self.settings = settings
        self.storage = storage
        self._cond = asyncio.Condition()
        self._current_day = utc_day_str()
        self._slots: Dict[Tuple[str, str], SlotState] = {}
        self._in_flight_by_key: Dict[str, int] = {k.alias: 0 for k in settings.keys}
        self._key_last_used_mono: Dict[str, float] = {k.alias: 0.0 for k in settings.keys}
        self._model_degraded_until: Dict[str, float] = {}
        self._recent_model_timeouts: Dict[str, Deque[float]] = {}
        self._last_global_dispatch_mono: float = 0.0
        self._global_backoff_until: float = 0.0
        self._recent_429_by_model: Dict[str, Deque[Tuple[float, str]]] = {}
        self._recent_global_429_models: Deque[Tuple[float, str]] = deque()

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
            self._in_flight_by_key.setdefault(key.alias, 0)
            self._key_last_used_mono.setdefault(key.alias, 0.0)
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
        max_wait_s: float = 90.0,
    ) -> SlotState:
        if not self.settings.keys:
            raise NoAvailableSlotError("No GEMINI_API_KEYS configured in gateway settings.")

        excluded = excluded_slots or set()
        deadline = time.monotonic() + max_wait_s

        while True:
            async with self._cond:
                self._roll_day_if_needed()
                now_wall = time.time()
                now_mono = time.monotonic()
                remaining = deadline - now_mono

                if now_wall < self._global_backoff_until:
                    if remaining > 0.05:
                        sleep_for = max(0.05, min(self._global_backoff_until - now_wall, remaining, 5.0))
                        try:
                            await asyncio.wait_for(self._cond.wait(), timeout=sleep_for)
                        except asyncio.TimeoutError:
                            pass
                        continue
                    raise NoAvailableSlotError(
                        f"Global 429 backoff active ({self._global_backoff_until - now_wall:.1f}s remaining)."
                    )

                if self.settings.global_min_interval_s > 0.0 and self._last_global_dispatch_mono > 0.0:
                    since_last = now_mono - self._last_global_dispatch_mono
                    if since_last < self.settings.global_min_interval_s:
                        gap = self.settings.global_min_interval_s - since_last
                        if remaining > 0.05:
                            sleep_for = max(0.05, min(gap, remaining, 5.0))
                            try:
                                await asyncio.wait_for(self._cond.wait(), timeout=sleep_for)
                            except asyncio.TimeoutError:
                                pass
                            continue

                candidates = self._candidate_models(tier, model_id, allow_fallback)

                ready: List[Tuple[Tuple[int, int, float, int, float], SlotState]] = []
                min_wait = float("inf")
                any_key_busy = False

                for t_rank, m_rank, mid in candidates:
                    degraded_until = self._model_degraded_until.get(mid, 0.0)
                    if now_wall < degraded_until:
                        min_wait = min(min_wait, degraded_until - now_wall)
                        continue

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

                        if self._in_flight_by_key.get(key.alias, 0) >= self.settings.max_concurrent_per_key:
                            any_key_busy = True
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

                        min_interval_s = (60.0 / max(1, slot.spec.rpm)) * self.settings.pacing_safety_factor
                        if min_interval_s > 0.0 and slot.last_used_mono > 0.0:
                            elapsed = now_mono - slot.last_used_mono
                            if elapsed < min_interval_s:
                                min_wait = min(min_wait, max(0.05, min_interval_s - elapsed))
                                continue

                        rpm_ratio = rpm_used / max(1, slot.spec.rpm)
                        key_last = self._key_last_used_mono.get(key.alias, 0.0)
                        score = (t_rank, m_rank, key_last, slot.daily_requests, rpm_ratio)
                        ready.append((score, slot))

                if ready:
                    ready.sort(key=lambda pair: pair[0])
                    chosen = ready[0][1]
                    chosen.recent_requests.append((now_mono, est_tokens))
                    chosen.last_used_mono = now_mono
                    self._last_global_dispatch_mono = now_mono
                    self._key_last_used_mono[chosen.key.alias] = now_mono
                    self._in_flight_by_key[chosen.key.alias] = self._in_flight_by_key.get(chosen.key.alias, 0) + 1
                    return chosen

                if (any_key_busy or min_wait < float("inf")) and remaining > 0.05:
                    sleep_for = min(remaining, min_wait if min_wait < float("inf") else 2.0, 5.0)
                    sleep_for = max(0.05, sleep_for)
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=sleep_for)
                    except asyncio.TimeoutError:
                        pass
                    continue

                raise NoAvailableSlotError(
                    f"No available key/model slot for tier={tier}, model_id={model_id} (est_tokens={est_tokens})."
                )

    async def release(self, slot: SlotState) -> None:
        async with self._cond:
            cur = self._in_flight_by_key.get(slot.key.alias, 0)
            self._in_flight_by_key[slot.key.alias] = max(0, cur - 1)
            self._cond.notify_all()

    async def record_completion(
        self,
        slot: SlotState,
        *,
        actual_tokens: int,
        success: bool,
    ) -> None:
        async with self._cond:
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
        async with self._cond:
            now_wall = time.time()
            now_mono = time.monotonic()
            mid = slot.spec.model_id
            if is_daily_exhausted:
                until = _next_utc_midnight_ts()
                slot.daily_requests = max(slot.daily_requests, slot.spec.rpd)
            else:
                delay = max(5.0, min(retry_after_s if retry_after_s is not None else 45.0, 300.0))
                until = now_wall + delay
            slot.cooldown_until = max(slot.cooldown_until, until)

            if not is_daily_exhausted:
                cutoff = now_mono - 20.0
                dq = self._recent_429_by_model.setdefault(mid, deque())
                dq.append((now_mono, slot.key.alias))
                while dq and dq[0][0] < cutoff:
                    dq.popleft()
                if len({k for _, k in dq}) >= 2:
                    self._model_degraded_until[mid] = max(
                        self._model_degraded_until.get(mid, 0.0),
                        now_wall + 35.0,
                    )

                self._recent_global_429_models.append((now_mono, mid))
                while self._recent_global_429_models and self._recent_global_429_models[0][0] < cutoff:
                    self._recent_global_429_models.popleft()
                if len({m for _, m in self._recent_global_429_models}) >= 2:
                    self._global_backoff_until = max(self._global_backoff_until, now_wall + 25.0)

            self._cond.notify_all()
        self.storage.set_cooldown(slot.key.alias, slot.spec.model_id, slot.cooldown_until)

    async def mark_transient_overloaded(
        self,
        slot: SlotState,
        *,
        delay_s: float = 30.0,
        model_wide: bool = False,
        is_timeout: bool = False,
    ) -> None:
        async with self._cond:
            now_wall = time.time()
            now_mono = time.monotonic()
            mid = slot.spec.model_id
            slot.cooldown_until = max(slot.cooldown_until, now_wall + delay_s)

            if model_wide:
                self._model_degraded_until[mid] = max(
                    self._model_degraded_until.get(mid, 0.0),
                    now_wall + delay_s,
                )

            if is_timeout:
                dq = self._recent_model_timeouts.setdefault(mid, deque())
                dq.append(now_mono)
                cutoff = now_mono - 60.0
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if len(dq) >= 2:
                    self._model_degraded_until[mid] = max(
                        self._model_degraded_until.get(mid, 0.0),
                        now_wall + delay_s,
                    )

            self._cond.notify_all()
        self.storage.set_cooldown(slot.key.alias, slot.spec.model_id, slot.cooldown_until)

    async def mark_auth_failed(self, key_alias: str, reason: str) -> None:
        async with self._cond:
            for (k_alias, _mid), slot in self._slots.items():
                if k_alias == key_alias:
                    slot.disabled_reason = f"auth: {reason}"
            self._cond.notify_all()
        for (k_alias, mid) in list(self._slots.keys()):
            if k_alias == key_alias:
                self.storage.disable_slot(k_alias, mid, f"auth: {reason}")

    async def mark_model_unsupported(self, key_alias: str, model_id: str, reason: str) -> None:
        async with self._cond:
            slot = self._slots.get((key_alias, model_id))
            if slot:
                slot.disabled_reason = f"unsupported: {reason}"
            self._cond.notify_all()
        self.storage.disable_slot(key_alias, model_id, f"unsupported: {reason}")

    def snapshot_slots(self) -> List[Dict]:
        now_wall = time.time()
        now_mono = time.monotonic()
        rows = []
        for slot in self._slots.values():
            rpm_used, tpm_used = slot.prune_window(now_mono)
            degraded_s = round(max(0.0, self._model_degraded_until.get(slot.spec.model_id, 0.0) - now_wall), 1)
            rows.append(
                {
                    "key_alias": slot.key.alias,
                    "key_masked": slot.key.masked,
                    "model_id": slot.spec.model_id,
                    "tier": slot.spec.tier,
                    "in_flight": self._in_flight_by_key.get(slot.key.alias, 0),
                    "rpm_used": rpm_used,
                    "rpm_limit": slot.spec.rpm,
                    "rpm_remaining": max(0, slot.spec.rpm - rpm_used),
                    "tpm_used": tpm_used,
                    "tpm_limit": slot.spec.tpm,
                    "tpm_remaining": max(0, slot.spec.tpm - tpm_used),
                    "daily_requests": slot.daily_requests,
                    "rpd_limit": slot.spec.rpd,
                    "rpd_remaining": max(0, slot.spec.rpd - slot.daily_requests),
                    "cooling_down_s": round(max(0.0, slot.cooldown_until - now_wall), 1),
                    "model_degraded_s": degraded_s,
                    "disabled_reason": slot.disabled_reason,
                }
            )
        return rows

    def snapshot_model_quotas(self) -> List[Dict]:
        now_wall = time.time()
        now_mono = time.monotonic()
        global_backoff_s = round(max(0.0, self._global_backoff_until - now_wall), 1)
        by_model: Dict[str, Dict] = {}
        for slot in self._slots.values():
            mid = slot.spec.model_id
            entry = by_model.setdefault(
                mid,
                {
                    "model_id": mid,
                    "tier": slot.spec.tier,
                    "keys_active": 0,
                    "rpm_used": 0,
                    "rpm_limit": 0,
                    "rpm_remaining": 0,
                    "tpm_used": 0,
                    "tpm_limit": 0,
                    "tpm_remaining": 0,
                    "rpd_used": 0,
                    "rpd_limit": 0,
                    "rpd_remaining": 0,
                    "model_degraded_s": round(
                        max(0.0, self._model_degraded_until.get(mid, 0.0) - now_wall), 1
                    ),
                    "global_backoff_s": global_backoff_s,
                },
            )
            if slot.disabled_reason:
                continue
            rpm_used, tpm_used = slot.prune_window(now_mono)
            entry["keys_active"] += 1
            entry["rpm_used"] += rpm_used
            entry["rpm_limit"] += slot.spec.rpm
            entry["rpm_remaining"] += max(0, slot.spec.rpm - rpm_used)
            entry["tpm_used"] += tpm_used
            entry["tpm_limit"] += slot.spec.tpm
            entry["tpm_remaining"] += max(0, slot.spec.tpm - tpm_used)
            entry["rpd_used"] += slot.daily_requests
            entry["rpd_limit"] += slot.spec.rpd
            entry["rpd_remaining"] += max(0, slot.spec.rpd - slot.daily_requests)
        return list(by_model.values())
