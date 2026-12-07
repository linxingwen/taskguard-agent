from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable

from taskguard.db import DEFAULT_DB_PATH, get_connection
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

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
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

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._handlers:
            return {
                "ok": False,
                "error_type": "UNKNOWN_TOOL",
                "error": f"未知工具: {name}",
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

        conn = get_connection(self.db_path)
        try:
            # Enforce read-only at SQLite connection level as second defense layer
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.execute(sql)
            rows = [dict(r) for r in cur.fetchall()]
            return {
                "ok": True,
                "row_count": len(rows),
                "rows": rows[:50],
            }
        except sqlite3.Error as exc:
            return {
                "ok": False,
                "blocked": False,
                "error_type": "SQL_EXECUTION_ERROR",
                "error": str(exc),
            }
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
                return {
                    "ok": True,
                    "services": {
                        service_name: {
                            **SERVICE_HEALTH_SNAPSHOT[service_name],
                            "recent_logs": logs,
                        }
                    },
                }

            cur = conn.execute(
                "SELECT service_name, COUNT(*) AS log_count, MAX(latency_ms) AS max_latency_ms "
                "FROM error_logs GROUP BY service_name"
            )
            stats = {r["service_name"]: dict(r) for r in cur.fetchall()}
            combined = {}
            for svc, info in SERVICE_HEALTH_SNAPSHOT.items():
                combined[svc] = {**info, "log_summary": stats.get(svc, {})}
            return {"ok": True, "services": combined}
        finally:
            conn.close()
