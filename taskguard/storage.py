from __future__ import annotations

import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from taskguard.schemas import AgentResponse

DEFAULT_RUNS_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "taskguard_runs.db"


class RunStore:
    """Isolated SQLite store for persisting and replaying agent execution traces."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_RUNS_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_code TEXT,
                    steps_taken INTEGER NOT NULL,
                    max_steps INTEGER NOT NULL,
                    self_corrected INTEGER NOT NULL,
                    total_duration_ms REAL NOT NULL,
                    guardrail_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    response_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_runs_created_at
                    ON agent_runs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_agent_runs_status
                    ON agent_runs(status);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def metrics(self, window: int = 500) -> dict[str, Any]:
        safe_window = max(1, min(window, 2000))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT status, steps_taken, self_corrected, total_duration_ms,
                       guardrail_count, response_json
                FROM agent_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_window,),
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return {
                "window": safe_window,
                "total_runs": 0,
                "by_status": {},
                "completion_rate_pct": 0.0,
                "block_rate_pct": 0.0,
                "self_correction_rate_pct": 0.0,
                "avg_steps": 0.0,
                "avg_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "tool_stats": {},
                "top_guardrail_rules": {},
            }

        by_status: dict[str, int] = {}
        durations: list[float] = []
        steps_sum = 0
        self_corrected_runs = 0
        tool_acc: dict[str, dict[str, Any]] = {}
        rule_counts: dict[str, int] = {}

        for row in rows:
            st = str(row["status"])
            by_status[st] = by_status.get(st, 0) + 1
            durations.append(float(row["total_duration_ms"]))
            steps_sum += int(row["steps_taken"])
            if row["self_corrected"]:
                self_corrected_runs += 1

            try:
                payload = json.loads(row["response_json"])
            except ValueError:
                continue

            for trace in payload.get("traces") or []:
                t_name = trace.get("tool_name")
                if not t_name:
                    continue
                bucket = tool_acc.setdefault(
                    t_name,
                    {"calls": 0, "ok": 0, "error": 0, "blocked": 0, "duration_sum": 0.0},
                )
                bucket["calls"] += 1
                t_status = trace.get("status", "ok")
                if t_status in ("ok", "error", "blocked"):
                    bucket[t_status] += 1
                bucket["duration_sum"] += float(trace.get("duration_ms") or 0.0)

            for event in payload.get("guardrail_events") or []:
                rule = str(event.get("rule") or "UNKNOWN_RULE")
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        ordered_durations = sorted(durations)
        p95_idx = max(0, min(len(ordered_durations) - 1, math.ceil(0.95 * len(ordered_durations)) - 1))

        tool_stats = {
            name: {
                "calls": info["calls"],
                "ok": info["ok"],
                "error": info["error"],
                "blocked": info["blocked"],
                "avg_duration_ms": round(info["duration_sum"] / max(1, info["calls"]), 2),
            }
            for name, info in sorted(tool_acc.items())
        }
        sorted_rules = dict(sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "window": safe_window,
            "total_runs": total,
            "by_status": by_status,
            "completion_rate_pct": round(by_status.get("completed", 0) / total * 100, 1),
            "block_rate_pct": round(by_status.get("blocked", 0) / total * 100, 1),
            "self_correction_rate_pct": round(self_corrected_runs / total * 100, 1),
            "avg_steps": round(steps_sum / total, 2),
            "avg_duration_ms": round(sum(durations) / total, 2),
            "p95_duration_ms": round(ordered_durations[p95_idx], 2),
            "tool_stats": tool_stats,
            "top_guardrail_rules": sorted_rules,
        }

    def save(self, response: AgentResponse) -> AgentResponse:
        run_id = response.run_id or f"run_{uuid.uuid4().hex[:12]}"
        created_at = response.created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        saved = response.model_copy(update={"run_id": run_id, "created_at": created_at})

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_runs (
                    run_id, query, status, error_code, steps_taken, max_steps,
                    self_corrected, total_duration_ms, guardrail_count, created_at, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saved.run_id,
                    saved.query,
                    saved.status,
                    saved.error_code,
                    saved.steps_taken,
                    saved.max_steps,
                    1 if saved.self_corrected else 0,
                    saved.total_duration_ms,
                    len(saved.guardrail_events),
                    saved.created_at,
                    saved.model_dump_json(),
                ),
            )
            conn.commit()
            return saved
        finally:
            conn.close()

    def metrics(self, window: int = 500) -> dict[str, Any]:
        safe_window = max(1, min(window, 2000))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT status, steps_taken, self_corrected, total_duration_ms,
                       guardrail_count, response_json
                FROM agent_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_window,),
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return {
                "window": safe_window,
                "total_runs": 0,
                "by_status": {},
                "completion_rate_pct": 0.0,
                "block_rate_pct": 0.0,
                "self_correction_rate_pct": 0.0,
                "avg_steps": 0.0,
                "avg_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "tool_stats": {},
                "top_guardrail_rules": {},
            }

        by_status: dict[str, int] = {}
        durations: list[float] = []
        steps_sum = 0
        self_corrected_runs = 0
        tool_acc: dict[str, dict[str, Any]] = {}
        rule_counts: dict[str, int] = {}

        for row in rows:
            st = str(row["status"])
            by_status[st] = by_status.get(st, 0) + 1
            durations.append(float(row["total_duration_ms"]))
            steps_sum += int(row["steps_taken"])
            if row["self_corrected"]:
                self_corrected_runs += 1

            try:
                payload = json.loads(row["response_json"])
            except ValueError:
                continue

            for trace in payload.get("traces") or []:
                t_name = trace.get("tool_name")
                if not t_name:
                    continue
                bucket = tool_acc.setdefault(
                    t_name,
                    {"calls": 0, "ok": 0, "error": 0, "blocked": 0, "duration_sum": 0.0},
                )
                bucket["calls"] += 1
                t_status = trace.get("status", "ok")
                if t_status in ("ok", "error", "blocked"):
                    bucket[t_status] += 1
                bucket["duration_sum"] += float(trace.get("duration_ms") or 0.0)

            for event in payload.get("guardrail_events") or []:
                rule = str(event.get("rule") or "UNKNOWN_RULE")
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        ordered_durations = sorted(durations)
        p95_idx = max(0, min(len(ordered_durations) - 1, math.ceil(0.95 * len(ordered_durations)) - 1))

        tool_stats = {
            name: {
                "calls": info["calls"],
                "ok": info["ok"],
                "error": info["error"],
                "blocked": info["blocked"],
                "avg_duration_ms": round(info["duration_sum"] / max(1, info["calls"]), 2),
            }
            for name, info in sorted(tool_acc.items())
        }
        sorted_rules = dict(sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "window": safe_window,
            "total_runs": total,
            "by_status": by_status,
            "completion_rate_pct": round(by_status.get("completed", 0) / total * 100, 1),
            "block_rate_pct": round(by_status.get("blocked", 0) / total * 100, 1),
            "self_correction_rate_pct": round(self_corrected_runs / total * 100, 1),
            "avg_steps": round(steps_sum / total, 2),
            "avg_duration_ms": round(sum(durations) / total, 2),
            "p95_duration_ms": round(ordered_durations[p95_idx], 2),
            "tool_stats": tool_stats,
            "top_guardrail_rules": sorted_rules,
        }

    def list_runs(self, limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        conn = self._connect()
        try:
            if status:
                cur = conn.execute(
                    """
                    SELECT run_id, query, status, error_code, steps_taken, max_steps,
                           self_corrected, total_duration_ms, guardrail_count, created_at
                    FROM agent_runs
                    WHERE status = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (status, safe_limit),
                )
            else:
                cur = conn.execute(
                    """
                    SELECT run_id, query, status, error_code, steps_taken, max_steps,
                           self_corrected, total_duration_ms, guardrail_count, created_at
                    FROM agent_runs
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                )
            rows = []
            for r in cur.fetchall():
                item = dict(r)
                item["self_corrected"] = bool(item["self_corrected"])
                rows.append(item)
            return rows
        finally:
            conn.close()

    def metrics(self, window: int = 500) -> dict[str, Any]:
        safe_window = max(1, min(window, 2000))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT status, steps_taken, self_corrected, total_duration_ms,
                       guardrail_count, response_json
                FROM agent_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_window,),
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return {
                "window": safe_window,
                "total_runs": 0,
                "by_status": {},
                "completion_rate_pct": 0.0,
                "block_rate_pct": 0.0,
                "self_correction_rate_pct": 0.0,
                "avg_steps": 0.0,
                "avg_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "tool_stats": {},
                "top_guardrail_rules": {},
            }

        by_status: dict[str, int] = {}
        durations: list[float] = []
        steps_sum = 0
        self_corrected_runs = 0
        tool_acc: dict[str, dict[str, Any]] = {}
        rule_counts: dict[str, int] = {}

        for row in rows:
            st = str(row["status"])
            by_status[st] = by_status.get(st, 0) + 1
            durations.append(float(row["total_duration_ms"]))
            steps_sum += int(row["steps_taken"])
            if row["self_corrected"]:
                self_corrected_runs += 1

            try:
                payload = json.loads(row["response_json"])
            except ValueError:
                continue

            for trace in payload.get("traces") or []:
                t_name = trace.get("tool_name")
                if not t_name:
                    continue
                bucket = tool_acc.setdefault(
                    t_name,
                    {"calls": 0, "ok": 0, "error": 0, "blocked": 0, "duration_sum": 0.0},
                )
                bucket["calls"] += 1
                t_status = trace.get("status", "ok")
                if t_status in ("ok", "error", "blocked"):
                    bucket[t_status] += 1
                bucket["duration_sum"] += float(trace.get("duration_ms") or 0.0)

            for event in payload.get("guardrail_events") or []:
                rule = str(event.get("rule") or "UNKNOWN_RULE")
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        ordered_durations = sorted(durations)
        p95_idx = max(0, min(len(ordered_durations) - 1, math.ceil(0.95 * len(ordered_durations)) - 1))

        tool_stats = {
            name: {
                "calls": info["calls"],
                "ok": info["ok"],
                "error": info["error"],
                "blocked": info["blocked"],
                "avg_duration_ms": round(info["duration_sum"] / max(1, info["calls"]), 2),
            }
            for name, info in sorted(tool_acc.items())
        }
        sorted_rules = dict(sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "window": safe_window,
            "total_runs": total,
            "by_status": by_status,
            "completion_rate_pct": round(by_status.get("completed", 0) / total * 100, 1),
            "block_rate_pct": round(by_status.get("blocked", 0) / total * 100, 1),
            "self_correction_rate_pct": round(self_corrected_runs / total * 100, 1),
            "avg_steps": round(steps_sum / total, 2),
            "avg_duration_ms": round(sum(durations) / total, 2),
            "p95_duration_ms": round(ordered_durations[p95_idx], 2),
            "tool_stats": tool_stats,
            "top_guardrail_rules": sorted_rules,
        }

    def get_run(self, run_id: str) -> AgentResponse | None:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT response_json FROM agent_runs WHERE run_id = ?",
                (run_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return AgentResponse.model_validate_json(row["response_json"])
        finally:
            conn.close()

    def metrics(self, window: int = 500) -> dict[str, Any]:
        safe_window = max(1, min(window, 2000))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT status, steps_taken, self_corrected, total_duration_ms,
                       guardrail_count, response_json
                FROM agent_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_window,),
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return {
                "window": safe_window,
                "total_runs": 0,
                "by_status": {},
                "completion_rate_pct": 0.0,
                "block_rate_pct": 0.0,
                "self_correction_rate_pct": 0.0,
                "avg_steps": 0.0,
                "avg_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "tool_stats": {},
                "top_guardrail_rules": {},
            }

        by_status: dict[str, int] = {}
        durations: list[float] = []
        steps_sum = 0
        self_corrected_runs = 0
        tool_acc: dict[str, dict[str, Any]] = {}
        rule_counts: dict[str, int] = {}

        for row in rows:
            st = str(row["status"])
            by_status[st] = by_status.get(st, 0) + 1
            durations.append(float(row["total_duration_ms"]))
            steps_sum += int(row["steps_taken"])
            if row["self_corrected"]:
                self_corrected_runs += 1

            try:
                payload = json.loads(row["response_json"])
            except ValueError:
                continue

            for trace in payload.get("traces") or []:
                t_name = trace.get("tool_name")
                if not t_name:
                    continue
                bucket = tool_acc.setdefault(
                    t_name,
                    {"calls": 0, "ok": 0, "error": 0, "blocked": 0, "duration_sum": 0.0},
                )
                bucket["calls"] += 1
                t_status = trace.get("status", "ok")
                if t_status in ("ok", "error", "blocked"):
                    bucket[t_status] += 1
                bucket["duration_sum"] += float(trace.get("duration_ms") or 0.0)

            for event in payload.get("guardrail_events") or []:
                rule = str(event.get("rule") or "UNKNOWN_RULE")
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        ordered_durations = sorted(durations)
        p95_idx = max(0, min(len(ordered_durations) - 1, math.ceil(0.95 * len(ordered_durations)) - 1))

        tool_stats = {
            name: {
                "calls": info["calls"],
                "ok": info["ok"],
                "error": info["error"],
                "blocked": info["blocked"],
                "avg_duration_ms": round(info["duration_sum"] / max(1, info["calls"]), 2),
            }
            for name, info in sorted(tool_acc.items())
        }
        sorted_rules = dict(sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "window": safe_window,
            "total_runs": total,
            "by_status": by_status,
            "completion_rate_pct": round(by_status.get("completed", 0) / total * 100, 1),
            "block_rate_pct": round(by_status.get("blocked", 0) / total * 100, 1),
            "self_correction_rate_pct": round(self_corrected_runs / total * 100, 1),
            "avg_steps": round(steps_sum / total, 2),
            "avg_duration_ms": round(sum(durations) / total, 2),
            "p95_duration_ms": round(ordered_durations[p95_idx], 2),
            "tool_stats": tool_stats,
            "top_guardrail_rules": sorted_rules,
        }

    def stats(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM agent_runs GROUP BY status"
            )
            by_status = {r["status"]: int(r["cnt"]) for r in cur.fetchall()}
            agg = conn.execute(
                """
                SELECT COUNT(*) AS total_runs,
                       SUM(CASE WHEN self_corrected = 1 THEN 1 ELSE 0 END) AS self_corrected_runs,
                       SUM(CASE WHEN guardrail_count > 0 THEN 1 ELSE 0 END) AS blocked_runs
                FROM agent_runs
                """
            ).fetchone()
            return {
                "total_runs": int(agg["total_runs"] or 0),
                "self_corrected_runs": int(agg["self_corrected_runs"] or 0),
                "blocked_runs": int(agg["blocked_runs"] or 0),
                "by_status": by_status,
            }
        finally:
            conn.close()

    def metrics(self, window: int = 500) -> dict[str, Any]:
        safe_window = max(1, min(window, 2000))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT status, steps_taken, self_corrected, total_duration_ms,
                       guardrail_count, response_json
                FROM agent_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_window,),
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return {
                "window": safe_window,
                "total_runs": 0,
                "by_status": {},
                "completion_rate_pct": 0.0,
                "block_rate_pct": 0.0,
                "self_correction_rate_pct": 0.0,
                "avg_steps": 0.0,
                "avg_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "tool_stats": {},
                "top_guardrail_rules": {},
            }

        by_status: dict[str, int] = {}
        durations: list[float] = []
        steps_sum = 0
        self_corrected_runs = 0
        tool_acc: dict[str, dict[str, Any]] = {}
        rule_counts: dict[str, int] = {}

        for row in rows:
            st = str(row["status"])
            by_status[st] = by_status.get(st, 0) + 1
            durations.append(float(row["total_duration_ms"]))
            steps_sum += int(row["steps_taken"])
            if row["self_corrected"]:
                self_corrected_runs += 1

            try:
                payload = json.loads(row["response_json"])
            except ValueError:
                continue

            for trace in payload.get("traces") or []:
                t_name = trace.get("tool_name")
                if not t_name:
                    continue
                bucket = tool_acc.setdefault(
                    t_name,
                    {"calls": 0, "ok": 0, "error": 0, "blocked": 0, "duration_sum": 0.0},
                )
                bucket["calls"] += 1
                t_status = trace.get("status", "ok")
                if t_status in ("ok", "error", "blocked"):
                    bucket[t_status] += 1
                bucket["duration_sum"] += float(trace.get("duration_ms") or 0.0)

            for event in payload.get("guardrail_events") or []:
                rule = str(event.get("rule") or "UNKNOWN_RULE")
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        ordered_durations = sorted(durations)
        p95_idx = max(0, min(len(ordered_durations) - 1, math.ceil(0.95 * len(ordered_durations)) - 1))

        tool_stats = {
            name: {
                "calls": info["calls"],
                "ok": info["ok"],
                "error": info["error"],
                "blocked": info["blocked"],
                "avg_duration_ms": round(info["duration_sum"] / max(1, info["calls"]), 2),
            }
            for name, info in sorted(tool_acc.items())
        }
        sorted_rules = dict(sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "window": safe_window,
            "total_runs": total,
            "by_status": by_status,
            "completion_rate_pct": round(by_status.get("completed", 0) / total * 100, 1),
            "block_rate_pct": round(by_status.get("blocked", 0) / total * 100, 1),
            "self_correction_rate_pct": round(self_corrected_runs / total * 100, 1),
            "avg_steps": round(steps_sum / total, 2),
            "avg_duration_ms": round(sum(durations) / total, 2),
            "p95_duration_ms": round(ordered_durations[p95_idx], 2),
            "tool_stats": tool_stats,
            "top_guardrail_rules": sorted_rules,
        }
