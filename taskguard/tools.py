from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

from taskguard.db import (
    DEFAULT_DB_PATH,
    get_connection,
    get_readonly_connection,
    get_table_columns,
)
from taskguard.guardrails import validate_readonly_sql
from taskguard.schemas import ToolSchema

RUNBOOK_ENTRIES: list[dict[str, Any]] = [
    {
        "id": "RB-502",
        "title": "服务 502 Bad Gateway 排查手册",
        "keywords": ["502", "bad gateway", "网关", "order-service", "payment-gateway"],
        "steps": [
            "1. 使用 check_service_health 检查 order-service 与上游 payment-gateway 的错误日志与延迟。",
            "2. 若出现 Upstream timeout 或 connection reset，重点检查上游连接池是否耗尽（DBPoolExhausted）。",
            "3. 临时止损：开启上游熔断降级，扩容 payment-gateway 数据库连接池（max_size 从 50 调至 100）。",
        ],
    },
    {
        "id": "RB-STOCK",
        "title": "库存异常与超卖/缺货订单排查手册",
        "keywords": ["库存", "stock", "缺货", "超卖", "out_of_stock", "inventory", "409"],
        "steps": [
            "1. 使用 query_readonly_sql 查询 products 表中 stock <= 5 的低库存或零库存商品。",
            "2. 关联 orders 表核对 status = 'failed_out_of_stock' 的失败订单明细。",
            "3. 对零库存商品（如 SKU-1003）及时下架或触发补货告警，避免前端继续下单报错 409。",
        ],
    },
    {
        "id": "RB-LATENCY",
        "title": "接口延迟飙升（504 / 高耗时）排查手册",
        "keywords": ["延迟", "latency", "504", "timeout", "慢", "耗时", "search-service"],
        "steps": [
            "1. 检查 error_logs 中 latency_ms > 1000 的慢请求分布。",
            "2. 若集中在 search-service，检查向量索引分片负载与缓存命中率。",
            "3. 若集中在 payment-gateway，排查慢 SQL 或连接池排队等待。",
        ],
    },
]

SERVICE_HEALTH_SNAPSHOT: dict[str, dict[str, Any]] = {
    "order-service": {
        "status": "degraded",
        "cpu_percent": 64.2,
        "memory_percent": 71.0,
        "recent_5xx": 2,
        "note": "受下游 payment-gateway 波动影响出现 502",
    },
    "payment-gateway": {
        "status": "unhealthy",
        "cpu_percent": 89.5,
        "memory_percent": 92.1,
        "recent_5xx": 1,
        "note": "连接池耗尽（DBPoolExhausted），平均延迟 4100ms",
    },
    "inventory-service": {
        "status": "healthy",
        "cpu_percent": 28.0,
        "memory_percent": 41.5,
        "recent_5xx": 0,
        "note": "存在 409 库存冲突告警（SKU-1003 库存为 0）",
    },
    "search-service": {
        "status": "degraded",
        "cpu_percent": 76.4,
        "memory_percent": 68.3,
        "recent_5xx": 1,
        "note": "向量检索延迟偏高（504）",
    },
}


class ToolRegistry:
    """MCP-style tool registry with JSON schemas and safe execution."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        sql_max_rows: int = 50,
        sql_timeout_sec: float = 1.5,
        sql_max_vm_steps: int = 100_000,
    ) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.sql_max_rows = max(1, sql_max_rows)
        self.sql_timeout_sec = max(0.05, sql_timeout_sec)
        self.sql_max_vm_steps = max(1_000, sql_max_vm_steps)
        self._schemas: dict[str, ToolSchema] = {}
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {}
        self._register_builtin_tools()

    def _register(
        self,
        schema: ToolSchema,
        handler: Callable[..., dict[str, Any]],
    ) -> None:
        self._schemas[schema.name] = schema
        self._handlers[schema.name] = handler

    def list_schemas(self) -> list[ToolSchema]:
        return list(self._schemas.values())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.parameters,
                },
            }
            for s in self._schemas.values()
        ]

    def _validate_tool_args(self, name: str, args: Any) -> str | None:
        if not isinstance(args, dict):
            return "工具参数必须为 JSON 对象（dict）。"

        schema = self._schemas[name].parameters
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for req_key in required:
            if req_key not in args or args[req_key] is None:
                return f"缺少必填参数: {req_key}"

        for key, value in args.items():
            if key not in properties:
                return f"包含未定义的参数: {key}"
            if value is None:
                continue
            expected_type = properties[key].get("type")
            if expected_type == "string" and not isinstance(value, str):
                return f"参数 `{key}` 类型错误，期望 string。"
            if expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                return f"参数 `{key}` 类型错误，期望 integer。"
            if expected_type == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
                return f"参数 `{key}` 类型错误，期望 number。"
            if expected_type == "boolean" and not isinstance(value, bool):
                return f"参数 `{key}` 类型错误，期望 boolean。"
            if expected_type == "array" and not isinstance(value, list):
                return f"参数 `{key}` 类型错误，期望 array。"
            if expected_type == "object" and not isinstance(value, dict):
                return f"参数 `{key}` 类型错误，期望 object。"

        return None

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._handlers:
            return {
                "ok": False,
                "error_type": "UNKNOWN_TOOL",
                "error": f"未知工具: {name}",
            }

        validation_error = self._validate_tool_args(name, args)
        if validation_error:
            return {
                "ok": False,
                "error_type": "INVALID_ARGS",
                "error": f"工具参数错误: {validation_error}",
            }

        try:
            return self._handlers[name](**args)
        except TypeError as exc:
            return {
                "ok": False,
                "error_type": "INVALID_ARGS",
                "error": f"工具参数错误: {exc}",
            }

    def _register_builtin_tools(self) -> None:
        self._register(
            ToolSchema(
                name="query_readonly_sql",
                description=(
                    "执行只读 SQLite SELECT 查询，支持表: products(id, sku, name, category, price, stock), "
                    "orders(id, order_no, product_id, quantity, total_amount, status, created_at), "
                    "error_logs(id, service_name, status_code, error_type, message, latency_ms, created_at)。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": "只读 SELECT SQL 语句",
                        }
                    },
                    "required": ["sql"],
                },
            ),
            self._query_readonly_sql,
        )

        self._register(
            ToolSchema(
                name="search_runbook",
                description="检索本地运维与业务排错手册（如 502、库存异常、延迟飙升）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "keyword": {
                            "type": "string",
                            "description": "检索关键词，例如 502、库存、延迟",
                        }
                    },
                    "required": ["keyword"],
                },
            ),
            self._search_runbook,
        )

        self._register(
            ToolSchema(
                name="check_service_health",
                description="查询微服务健康状态与最近异常日志统计。不传 service_name 则返回全部服务。",
                parameters={
                    "type": "object",
                    "properties": {
                        "service_name": {
                            "type": "string",
                            "description": "可选服务名，如 order-service、payment-gateway",
                        }
                    },
                    "required": [],
                },
            ),
            self._check_service_health,
        )

    def _query_readonly_sql(self, sql: str) -> dict[str, Any]:
        check = validate_readonly_sql(sql)
        if not check.allowed:
            return {
                "ok": False,
                "blocked": True,
                "rule": check.rule,
                "error_type": "GUARDRAIL_BLOCKED",
                "error": check.reason,
            }

        conn: sqlite3.Connection | None = None
        step_interval = 1_000
        vm_steps = 0
        aborted_by_limit = False
        start_ts = time.perf_counter()

        def _progress_handler() -> int:
            nonlocal vm_steps, aborted_by_limit
            vm_steps += step_interval
            if (time.perf_counter() - start_ts) > self.sql_timeout_sec or vm_steps > self.sql_max_vm_steps:
                aborted_by_limit = True
                return 1
            return 0

        try:
            # Defense-in-depth: read-only URI mode + PRAGMA query_only = ON + VM progress circuit breaker
            conn = get_readonly_connection(self.db_path)
            conn.execute("PRAGMA query_only = ON;")
            conn.set_progress_handler(_progress_handler, step_interval)
            cur = conn.execute(sql)
            fetched = cur.fetchmany(self.sql_max_rows + 1)
            truncated = len(fetched) > self.sql_max_rows
            rows = [dict(r) for r in fetched[: self.sql_max_rows]]
            return {
                "ok": True,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": rows,
            }
        except sqlite3.OperationalError as exc:
            if aborted_by_limit:
                return {
                    "ok": False,
                    "blocked": False,
                    "error_type": "SQL_TIMEOUT",
                    "error": (
                        f"SQL 执行触发资源熔断（超过 {self.sql_timeout_sec}s "
                        f"或最大指令步数 {self.sql_max_vm_steps} 限制）。"
                    ),
                }
            err_text = str(exc)
            payload: dict[str, Any] = {
                "ok": False,
                "blocked": False,
                "error_type": "SQL_EXECUTION_ERROR",
                "error": err_text,
            }
            lower_err = err_text.lower()
            if "no such column" in lower_err or "no such table" in lower_err:
                try:
                    payload["schema_hint"] = get_table_columns(self.db_path)
                except sqlite3.Error:
                    pass
            return payload
        except sqlite3.Error as exc:
            return {
                "ok": False,
                "blocked": False,
                "error_type": "SQL_EXECUTION_ERROR",
                "error": str(exc),
            }
        finally:
            if conn is not None:
                try:
                    conn.set_progress_handler(None, 0)
                finally:
                    conn.close()

    def _search_runbook(self, keyword: str) -> dict[str, Any]:
        kw = keyword.strip().lower()
        matches = []
        for entry in RUNBOOK_ENTRIES:
            haystack = " ".join(
                [entry["title"], *entry["keywords"], *entry["steps"]]
            ).lower()
            if any(token in haystack for token in kw.split() if token):
                matches.append(
                    {
                        "id": entry["id"],
                        "title": entry["title"],
                        "steps": entry["steps"],
                    }
                )
        return {
            "ok": True,
            "match_count": len(matches),
            "matches": matches,
        }

    def _check_service_health(self, service_name: str | None = None) -> dict[str, Any]:
        conn = get_connection(self.db_path)
        try:
            cur_agg = conn.execute(
                """
                SELECT service_name,
                       COUNT(*) AS log_count,
                       SUM(CASE WHEN status_code >= 500 THEN 1 ELSE 0 END) AS recent_5xx,
                       MAX(latency_ms) AS max_latency_ms,
                       ROUND(AVG(latency_ms), 1) AS avg_latency_ms
                FROM error_logs
                GROUP BY service_name
                """
            )
            stats = {r["service_name"]: dict(r) for r in cur_agg.fetchall()}

            if service_name:
                if service_name not in SERVICE_HEALTH_SNAPSHOT:
                    return {
                        "ok": False,
                        "error_type": "SERVICE_NOT_FOUND",
                        "error": f"未找到服务: {service_name}",
                    }
                cur = conn.execute(
                    "SELECT status_code, error_type, message, latency_ms, created_at "
                    "FROM error_logs WHERE service_name = ? ORDER BY id DESC LIMIT 5",
                    (service_name,),
                )
                logs = [dict(r) for r in cur.fetchall()]
                svc_stats = stats.get(service_name, {})
                return {
                    "ok": True,
                    "services": {
                        service_name: {
                            **SERVICE_HEALTH_SNAPSHOT[service_name],
                            "recent_5xx": int(svc_stats.get("recent_5xx") or 0),
                            "avg_latency_ms": float(svc_stats.get("avg_latency_ms") or 0.0),
                            "recent_logs": logs,
                        }
                    },
                }

            combined = {}
            for svc, info in SERVICE_HEALTH_SNAPSHOT.items():
                svc_stats = stats.get(svc, {})
                combined[svc] = {
                    **info,
                    "recent_5xx": int(svc_stats.get("recent_5xx") or 0),
                    "avg_latency_ms": float(svc_stats.get("avg_latency_ms") or 0.0),
                    "log_summary": svc_stats,
                }
            return {"ok": True, "services": combined}
        finally:
            conn.close()
