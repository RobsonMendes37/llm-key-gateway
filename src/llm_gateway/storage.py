"""SQLite WAL audit trail and daily quota persistence for llm-key-gateway."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def utc_day_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class AuditStorage:
    """Thread-safe SQLite WAL store tracking every gateway request and daily quota slot."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 30000;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                job_tag TEXT NOT NULL,
                key_alias TEXT NOT NULL,
                model_id TEXT NOT NULL,
                tier TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                prompt_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                retry_count INTEGER DEFAULT 0,
                error_type TEXT,
                error_detail TEXT,
                payload_hash TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_request_logs_ts ON request_logs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_request_logs_job ON request_logs(job_tag);

            CREATE TABLE IF NOT EXISTS quota_daily_usage (
                day_utc TEXT NOT NULL,
                key_alias TEXT NOT NULL,
                model_id TEXT NOT NULL,
                requests_used INTEGER DEFAULT 0,
                tokens_used INTEGER DEFAULT 0,
                cooldown_until_ts REAL DEFAULT 0.0,
                disabled_reason TEXT,
                PRIMARY KEY (day_utc, key_alias, model_id)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record_request(
        self,
        *,
        job_tag: str,
        key_alias: str,
        model_id: str,
        tier: str,
        status_code: int,
        latency_ms: int,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        retry_count: int = 0,
        error_type: Optional[str] = None,
        error_detail: Optional[str] = None,
        payload_hash: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, job_tag, key_alias, model_id, tier, status_code,
                    latency_ms, prompt_tokens, output_tokens, total_tokens,
                    retry_count, error_type, error_detail, payload_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    job_tag,
                    key_alias,
                    model_id,
                    tier,
                    status_code,
                    latency_ms,
                    prompt_tokens,
                    output_tokens,
                    total_tokens,
                    retry_count,
                    error_type,
                    (error_detail or "")[:500] if error_detail else None,
                    payload_hash,
                ),
            )
            self._conn.commit()

    def increment_usage(
        self,
        key_alias: str,
        model_id: str,
        requests_delta: int = 1,
        tokens_delta: int = 0,
        day_utc: Optional[str] = None,
    ) -> None:
        day = day_utc or utc_day_str()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO quota_daily_usage (day_utc, key_alias, model_id, requests_used, tokens_used)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(day_utc, key_alias, model_id)
                DO UPDATE SET
                    requests_used = requests_used + excluded.requests_used,
                    tokens_used = tokens_used + excluded.tokens_used
                """,
                (day, key_alias, model_id, requests_delta, tokens_delta),
            )
            self._conn.commit()

    def set_cooldown(
        self,
        key_alias: str,
        model_id: str,
        cooldown_until_ts: float,
        day_utc: Optional[str] = None,
    ) -> None:
        day = day_utc or utc_day_str()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO quota_daily_usage (day_utc, key_alias, model_id, cooldown_until_ts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day_utc, key_alias, model_id)
                DO UPDATE SET cooldown_until_ts = MAX(cooldown_until_ts, excluded.cooldown_until_ts)
                """,
                (day, key_alias, model_id, cooldown_until_ts),
            )
            self._conn.commit()

    def disable_slot(
        self,
        key_alias: str,
        model_id: str,
        reason: str,
        day_utc: Optional[str] = None,
    ) -> None:
        day = day_utc or utc_day_str()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO quota_daily_usage (day_utc, key_alias, model_id, disabled_reason)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day_utc, key_alias, model_id)
                DO UPDATE SET disabled_reason = excluded.disabled_reason
                """,
                (day, key_alias, model_id, reason[:300]),
            )
            self._conn.commit()

    def get_daily_usage_map(self, day_utc: Optional[str] = None) -> Dict[Tuple[str, str], Dict[str, Any]]:
        day = day_utc or utc_day_str()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT key_alias, model_id, requests_used, tokens_used, cooldown_until_ts, disabled_reason
                FROM quota_daily_usage
                WHERE day_utc = ?
                """,
                (day,),
            ).fetchall()
        return {
            (r["key_alias"], r["model_id"]): {
                "requests_used": r["requests_used"],
                "tokens_used": r["tokens_used"],
                "cooldown_until_ts": r["cooldown_until_ts"] or 0.0,
                "disabled_reason": r["disabled_reason"],
            }
            for r in rows
        }

    def get_stats(self, day_utc: Optional[str] = None) -> Dict[str, Any]:
        day = day_utc or utc_day_str()
        with self._lock:
            summary = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END) AS ok_calls,
                    SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS rate_limited_calls,
                    SUM(CASE WHEN status_code NOT IN (200, 429) THEN 1 ELSE 0 END) AS error_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    ROUND(AVG(CASE WHEN status_code = 200 THEN latency_ms END), 1) AS avg_latency_ms
                FROM request_logs
                """
            ).fetchone()
            by_model = [
                dict(r)
                for r in self._conn.execute(
                    """
                    SELECT
                        model_id,
                        COUNT(*) AS calls,
                        SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END) AS ok_calls,
                        SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS rate_limited_calls,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens
                    FROM request_logs
                    GROUP BY model_id
                    ORDER BY ok_calls DESC, calls DESC
                    """
                ).fetchall()
            ]
            by_key = [
                dict(r)
                for r in self._conn.execute(
                    """
                    SELECT
                        key_alias,
                        COUNT(*) AS calls,
                        SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END) AS ok_calls,
                        SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS rate_limited_calls,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens
                    FROM request_logs
                    GROUP BY key_alias
                    ORDER BY key_alias ASC
                    """
                ).fetchall()
            ]
            daily_slots = [
                dict(r)
                for r in self._conn.execute(
                    """
                    SELECT day_utc, key_alias, model_id, requests_used, tokens_used, cooldown_until_ts, disabled_reason
                    FROM quota_daily_usage
                    WHERE day_utc = ?
                    ORDER BY model_id, key_alias
                    """,
                    (day,),
                ).fetchall()
            ]
        return {
            "day_utc": day,
            "summary": dict(summary) if summary else {},
            "by_model": by_model,
            "by_key": by_key,
            "daily_slots": daily_slots,
        }

    def get_history(
        self,
        limit: int = 50,
        offset: int = 0,
        job_tag: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if job_tag:
                rows = self._conn.execute(
                    """
                    SELECT * FROM request_logs
                    WHERE job_tag = ?
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (job_tag, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM request_logs
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
        return [dict(r) for r in rows]
