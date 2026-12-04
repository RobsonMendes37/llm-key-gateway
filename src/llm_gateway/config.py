"""Configuration loader, masked key credentials, and per-model quota specs."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def mask_secret(secret: str) -> str:
    """Returns a non-sensitive masked identifier for logs and audit storage."""
    clean = (secret or "").strip()
    if len(clean) <= 10:
        return "***"
    return f"{clean[:6]}...{clean[-4:]}"


@dataclass(frozen=True)
class KeyConfig:
    """API credential descriptor whose secret is excluded from repr/serialization."""

    alias: str
    masked: str
    secret: str = field(repr=False)


@dataclass(frozen=True)
class ModelQuotaSpec:
    """Per-key quota limits and capability flags for a Gemini or Gemma model."""

    model_id: str
    tier: str
    rpm: int
    tpm: int
    rpd: int
    supports_response_schema: bool = True
    supports_system_instruction: bool = True


DEFAULT_MODEL_SPECS: Dict[str, ModelQuotaSpec] = {
    # Triage tier (fast Flash-Lite models with generous RPD & 250K TPM)
    "gemini-3.5-flash-lite": ModelQuotaSpec("gemini-3.5-flash-lite", "triage", 15, 250_000, 500, True, True),
    "gemini-3.1-flash-lite": ModelQuotaSpec("gemini-3.1-flash-lite", "triage", 15, 250_000, 500, True, True),
    # High-volume open weights (30 RPM / 14.4K RPD, smaller 16K TPM window)
    "gemma-4-26b-a4b-it": ModelQuotaSpec("gemma-4-26b-a4b-it", "high_volume", 30, 16_000, 14_400, False, False),
    "gemma-4-31b-it": ModelQuotaSpec("gemma-4-31b-it", "high_volume", 30, 16_000, 14_400, False, False),
    # Judge tier (stronger Flash reasoning models)
    "gemini-3.8-flash": ModelQuotaSpec("gemini-3.8-flash", "judge", 5, 250_000, 20, True, True),
    "gemini-3.6-flash": ModelQuotaSpec("gemini-3.6-flash", "judge", 5, 250_000, 20, True, True),
    "gemini-3-flash-preview": ModelQuotaSpec("gemini-3-flash-preview", "judge", 5, 250_000, 20, True, True),
    "gemini-4-hydrogen": ModelQuotaSpec("gemini-4-hydrogen", "judge", 5, 250_000, 20, True, True),
}

DEFAULT_TIER_MODELS: Dict[str, List[str]] = {
    "triage": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
    "high_volume": ["gemma-4-26b-a4b-it", "gemma-4-31b-it"],
    "judge": ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"],
}

TIER_FALLBACKS: Dict[str, List[str]] = {
    "triage": [],
    "high_volume": ["triage"],
    "judge": ["triage"],
}


def infer_model_spec(model_id: str, tier: str) -> ModelQuotaSpec:
    """Returns a known ModelQuotaSpec or infers sensible defaults from model family naming."""
    clean_id = model_id.strip()
    if clean_id in DEFAULT_MODEL_SPECS:
        spec = DEFAULT_MODEL_SPECS[clean_id]
        if spec.tier != tier:
            return ModelQuotaSpec(
                model_id=spec.model_id,
                tier=tier,
                rpm=spec.rpm,
                tpm=spec.tpm,
                rpd=spec.rpd,
                supports_response_schema=spec.supports_response_schema,
                supports_system_instruction=spec.supports_system_instruction,
            )
        return spec

    lower = clean_id.lower()
    if "gemma" in lower:
        return ModelQuotaSpec(clean_id, tier, 30, 16_000, 14_400, False, False)
    if "flash-lite" in lower:
        rpd = 20 if "2.5" in lower else 500
        rpm = 10 if "2.5" in lower else 15
        return ModelQuotaSpec(clean_id, tier, rpm, 250_000, rpd, True, True)
    return ModelQuotaSpec(clean_id, tier, 5, 250_000, 20, True, True)


def _parse_csv_env(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_api_keys(raw_keys: str) -> List[KeyConfig]:
    """Parses comma/whitespace-separated API keys without preserving trailing ellipses."""
    tokens = [t.strip().rstrip(".") for t in re.split(r"[\s,;]+", raw_keys or "") if t.strip()]
    seen = set()
    configs: List[KeyConfig] = []
    for tok in tokens:
        if tok in seen:
            continue
        seen.add(tok)
        idx = len(configs) + 1
        configs.append(KeyConfig(alias=f"key_{idx:02d}", masked=mask_secret(tok), secret=tok))
    return configs


@dataclass
class GatewaySettings:
    """Runtime settings for llm-key-gateway."""

    keys: List[KeyConfig]
    host: str
    port: int
    db_path: Path
    base_url: str
    tier_models: Dict[str, List[str]]
    model_specs: Dict[str, ModelQuotaSpec]
    max_concurrent_per_key: int = 1
    pacing_safety_factor: float = 1.15
    global_min_interval_s: float = 1.2
    judge_timeout_s: float = 120.0
    triage_timeout_s: float = 60.0

    @classmethod
    def from_env(cls, env_file: Optional[Path | str] = None) -> "GatewaySettings":
        target_env = Path(env_file) if env_file else (BASE_DIR / ".env")
        if target_env.exists():
            load_dotenv(target_env, override=False)
        elif env_file is None:
            load_dotenv(override=False)

        keys = parse_api_keys(os.getenv("GEMINI_API_KEYS", ""))
        host = os.getenv("GATEWAY_HOST", "127.0.0.1")
        port = int(os.getenv("GATEWAY_PORT", "8100"))
        raw_db = os.getenv("GATEWAY_DB_PATH", str(BASE_DIR / "data" / "gateway_audit.db"))
        db_path = Path(raw_db)
        if not db_path.is_absolute():
            db_path = BASE_DIR / db_path
        base_url = os.getenv("GATEWAY_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        max_concurrent_per_key = max(1, int(os.getenv("GATEWAY_MAX_CONCURRENT_PER_KEY", "1")))
        pacing_safety_factor = max(0.0, float(os.getenv("GATEWAY_PACING_SAFETY_FACTOR", "1.15")))
        global_min_interval_s = max(0.0, float(os.getenv("GATEWAY_GLOBAL_MIN_INTERVAL_S", "1.2")))
        judge_timeout_s = max(5.0, float(os.getenv("GATEWAY_JUDGE_TIMEOUT_S", "120.0")))
        triage_timeout_s = max(5.0, float(os.getenv("GATEWAY_TRIAGE_TIMEOUT_S", "60.0")))

        tier_models = {
            "triage": _parse_csv_env("GATEWAY_TRIAGE_MODELS", DEFAULT_TIER_MODELS["triage"]),
            "high_volume": _parse_csv_env("GATEWAY_HIGH_VOLUME_MODELS", DEFAULT_TIER_MODELS["high_volume"]),
            "judge": _parse_csv_env("GATEWAY_JUDGE_MODELS", DEFAULT_TIER_MODELS["judge"]),
        }

        specs: Dict[str, ModelQuotaSpec] = {}
        for tier_name, ids in tier_models.items():
            for mid in ids:
                specs[mid] = infer_model_spec(mid, tier_name)

        return cls(
            keys=keys,
            host=host,
            port=port,
            db_path=db_path,
            base_url=base_url,
            tier_models=tier_models,
            model_specs=specs,
            max_concurrent_per_key=max_concurrent_per_key,
            pacing_safety_factor=pacing_safety_factor,
            global_min_interval_s=global_min_interval_s,
            judge_timeout_s=judge_timeout_s,
            triage_timeout_s=triage_timeout_s,
        )
