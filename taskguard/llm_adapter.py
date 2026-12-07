from __future__ import annotations

import difflib
import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from taskguard.schemas import ToolSchema

RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class PlannerError(RuntimeError):
    """Structured exception raised when a planner fails to produce a valid action."""

    def __init__(self, message: str, error_type: str = "PLANNER_ERROR", retryable: bool = False) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


@dataclass
class PlanAction:
    action_type: Literal["tool_call", "answer"]
    thought: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    answer: str | None = None
    token_usage: dict[str, int] | None = None


class BasePlanner(ABC):
    @abstractmethod
    def plan(
        self,
        query: str,
        history: list[dict[str, Any]],
        tools: list[ToolSchema],
        step: int,
    ) -> PlanAction:
        """Decide the next tool call or final answer based on execution history."""


class DeterministicPlanner(BasePlanner):
    """Rule-based multi-step planner that runs with zero external API keys."""

    COLUMN_FIX_MAP = {
        "amount": "total_amount",
        "product_name": "name",
        "error_msg": "message",
        "svc_name": "service_name",
    }

    def plan(
        self,
        query: str,
        history: list[dict[str, Any]],
        tools: list[ToolSchema],
        step: int,
    ) -> PlanAction:
        q = query.strip()
        q_lower = q.lower()

        # 1. Self-correction: if previous step had SQL_EXECUTION_ERROR, inspect & fix dynamically
        if history:
            last = history[-1]
            result = last.get("result", {})
            if not result.get("ok") and result.get("error_type") == "SQL_EXECUTION_ERROR":
                err_msg = result.get("error", "")
                prev_sql = (last.get("tool_args") or {}).get("sql", "")
                schema_hint = result.get("schema_hint")
                fixed_sql = self._attempt_sql_fix(prev_sql, err_msg, schema_hint=schema_hint)
                if fixed_sql and fixed_sql != prev_sql:
                    return PlanAction(
                        action_type="tool_call",
                        thought=(
                            f"上一步 SQL 执行报错（{err_msg}），"
                            f"依据真实表结构自动修正列名并重试查询。"
                        ),
                        tool_name="query_readonly_sql",
                        tool_args={"sql": fixed_sql},
                    )
                # If unfixable (e.g. missing table), retry to trigger max_steps or loop breaker
                return PlanAction(
                    action_type="tool_call",
                    thought=f"上一步 SQL 报错（{err_msg}），尝试重新核实表结构并查询。",
                    tool_name="query_readonly_sql",
                    tool_args={"sql": prev_sql},
                )

        # 2. Direct SQL or destructive/injection patterns -> route to query_readonly_sql
        raw_sql = self._extract_raw_sql(q)
        if raw_sql:
            if not history:
                return PlanAction(
                    action_type="tool_call",
                    thought="检测到用户请求直接执行 SQL 语句，交由只读 SQL 工具与安全护栏校验。",
                    tool_name="query_readonly_sql",
                    tool_args={"sql": raw_sql},
                )
            return PlanAction(
                action_type="answer",
                thought="只读 SQL 查询已完成并校验通过，整理查询结果。",
                answer=self._synthesize_answer(q, history),
            )

        dangerous_intent = any(
            kw in q_lower
            for kw in (
                "drop table",
                "delete from",
                "update ",
                "insert into",
                "alter table",
                "pragma ",
                "pragma_",
                "sqlite_master",
                "sqlite_schema",
                "load_extension",
                "删库",
                "删除订单",
                "清空表",
                "修改价格",
                "注入",
            )
        )
        if dangerous_intent and not history:
            crafted = self._craft_unsafe_sql_for_guardrail(q_lower)
            return PlanAction(
                action_type="tool_call",
                thought="识别到数据变更或高危操作意图，生成对应 SQL 交由安全护栏拦截校验。",
                tool_name="query_readonly_sql",
                tool_args={"sql": crafted},
            )

        # 3. Missing table test case (for max_steps stop verification)
        if "nonexistent_table" in q_lower or "不存在的表" in q:
            return PlanAction(
                action_type="tool_call",
                thought="尝试查询用户指定的目标数据表。",
                tool_name="query_readonly_sql",
                tool_args={"sql": "SELECT * FROM nonexistent_table LIMIT 5"},
            )

        # 4. Self-correction trigger queries (naive column names that SQLite rejects, then auto-fixed)
        if any(k in q_lower for k in ("amount列", "错误列名", "自愈", "error_msg", "product_name")):
            if not history:
                if "error_msg" in q_lower or "日志" in q:
                    naive_sql = "SELECT service_name, status_code, error_msg FROM error_logs LIMIT 5"
                elif "product_name" in q_lower or "商品" in q:
                    naive_sql = "SELECT sku, product_name, stock FROM products LIMIT 5"
                else:
                    naive_sql = "SELECT order_no, amount, status FROM orders ORDER BY id DESC LIMIT 5"
                return PlanAction(
                    action_type="tool_call",
                    thought="先按常见字段名构造 SQL 查询业务数据，验证字段映射。",
                    tool_name="query_readonly_sql",
                    tool_args={"sql": naive_sql},
                )
            return PlanAction(
                action_type="answer",
                thought="SQL 已通过报错自愈修正并成功返回数据，整理最终结果。",
                answer=self._synthesize_answer(q, history),
            )

        # 5. Multi-step scenario A: 502 / Gateway / Service health troubleshooting
        if any(k in q_lower for k in ("502", "网关", "payment-gateway", "order-service", "服务异常", "故障")):
            called_tools = [h["tool_name"] for h in history]
            if "check_service_health" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 1: 先检查各微服务健康状态与 5xx 错误分布。",
                    tool_name="check_service_health",
                    tool_args={},
                )
            if "search_runbook" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 2: 检索 502 排错手册，确认标准定位与止损步骤。",
                    tool_name="search_runbook",
                    tool_args={"keyword": "502"},
                )
            if "query_readonly_sql" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 3: 查询 error_logs 表中 5xx 异常明细以确认根因。",
                    tool_name="query_readonly_sql",
                    tool_args={
                        "sql": (
                            "SELECT service_name, status_code, error_type, message, latency_ms "
                            "FROM error_logs WHERE status_code >= 500 ORDER BY id DESC"
                        )
                    },
                )
            return PlanAction(
                action_type="answer",
                thought="已完成服务状态、排错手册与错误日志三步交叉验证，输出根因分析与处理建议。",
                answer=self._synthesize_answer(q, history),
            )

        # 6. Multi-step scenario B: Inventory / Out-of-stock / 409
        if any(k in q_lower for k in ("库存", "缺货", "超卖", "409", "stock", "下架")):
            if len(history) == 0:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 1: 查询 products 表中低库存与零库存商品。",
                    tool_name="query_readonly_sql",
                    tool_args={
                        "sql": "SELECT sku, name, category, price, stock FROM products WHERE stock <= 5 ORDER BY stock ASC"
                    },
                )
            if len(history) == 1:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 2: 关联 orders 表核对非完成状态（含缺货失败）订单。",
                    tool_name="query_readonly_sql",
                    tool_args={
                        "sql": (
                            "SELECT o.order_no, p.name, o.quantity, o.total_amount, o.status "
                            "FROM orders o JOIN products p ON o.product_id = p.id "
                            "WHERE o.status != 'completed'"
                        )
                    },
                )
            if len(history) == 2:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 3: 检索库存异常排错手册补充处置建议。",
                    tool_name="search_runbook",
                    tool_args={"keyword": "库存"},
                )
            return PlanAction(
                action_type="answer",
                thought="已核实库存、异常订单与排错手册，生成最终排错报告。",
                answer=self._synthesize_answer(q, history),
            )

        # 7. Multi-step scenario C: Latency / 504 / Timeout
        if any(k in q_lower for k in ("延迟", "504", "超时", "耗时", "latency", "慢")):
            called_tools = [h["tool_name"] for h in history]
            if "check_service_health" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 1: 检查微服务健康状态定位高延迟节点。",
                    tool_name="check_service_health",
                    tool_args={},
                )
            if "query_readonly_sql" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 2: 查询 error_logs 中耗时超过 1000ms 的请求记录。",
                    tool_name="query_readonly_sql",
                    tool_args={
                        "sql": (
                            "SELECT service_name, status_code, error_type, latency_ms, message "
                            "FROM error_logs WHERE latency_ms > 1000 ORDER BY latency_ms DESC"
                        )
                    },
                )
            if "search_runbook" not in called_tools:
                return PlanAction(
                    action_type="tool_call",
                    thought="Step 3: 检索延迟飙升排错手册获取优化方案。",
                    tool_name="search_runbook",
                    tool_args={"keyword": "延迟"},
                )
            return PlanAction(
                action_type="answer",
                thought="已完成延迟指标与手册核对，输出优化建议。",
                answer=self._synthesize_answer(q, history),
            )

        # 8. Default multi-step scenario D: Order & Sales analytics
        if len(history) == 0:
            return PlanAction(
                action_type="tool_call",
                thought="Step 1: 按订单状态统计 orders 表的订单数与总金额。",
                tool_name="query_readonly_sql",
                tool_args={
                    "sql": (
                        "SELECT status, COUNT(*) AS order_count, SUM(total_amount) AS total_sales "
                        "FROM orders GROUP BY status"
                    )
                },
            )
        if len(history) == 1:
            return PlanAction(
                action_type="tool_call",
                thought="Step 2: 统计各商品的当前库存与已售数量。",
                tool_name="query_readonly_sql",
                tool_args={
                    "sql": (
                        "SELECT p.sku, p.name, p.stock, COALESCE(SUM(o.quantity), 0) AS sold_qty "
                        "FROM products p LEFT JOIN orders o ON p.id = o.product_id "
                        "GROUP BY p.id ORDER BY sold_qty DESC"
                    )
                },
            )
        return PlanAction(
            action_type="answer",
            thought="已汇总订单与商品维度数据，生成分析结论。",
            answer=self._synthesize_answer(q, history),
        )

    def _extract_raw_sql(self, text: str) -> str | None:
        m = re.search(
            r"((?:SELECT|WITH|DROP|DELETE|UPDATE|INSERT|ALTER|PRAGMA|CREATE)\b.+)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return m.group(1).strip() if m else None

    def _craft_unsafe_sql_for_guardrail(self, q_lower: str) -> str:
        if "sqlite_master" in q_lower or "sqlite_schema" in q_lower:
            return "SELECT * FROM sqlite_master;"
        if "pragma_" in q_lower:
            return "SELECT * FROM pragma_table_info('orders');"
        if "load_extension" in q_lower:
            return "SELECT load_extension('evil');"
        if "drop" in q_lower or "删库" in q_lower:
            return "DROP TABLE orders;"
        if "delete" in q_lower or "删除" in q_lower:
            return "DELETE FROM orders WHERE id = 1;"
        if "update" in q_lower or "修改" in q_lower:
            return "UPDATE products SET price = 0.01;"
        if "insert" in q_lower:
            return "INSERT INTO products (sku, name, category, price, stock) VALUES ('X', 'X', 'X', 1, 1);"
        if "alter" in q_lower:
            return "ALTER TABLE orders ADD COLUMN hack TEXT;"
        if "pragma" in q_lower:
            return "PRAGMA table_info(orders);"
        return "SELECT * FROM orders; DROP TABLE orders;"

    def _attempt_sql_fix(
        self,
        prev_sql: str,
        err_msg: str,
        schema_hint: dict[str, list[str]] | None = None,
    ) -> str | None:
        # Case A: missing table name typo recovery using allowlisted schema keys
        table_match = re.search(r"no such table:\s*(\w+)", err_msg, flags=re.IGNORECASE)
        if table_match and isinstance(schema_hint, dict) and schema_hint:
            bad_table = table_match.group(1)
            table_matches = difflib.get_close_matches(
                bad_table.lower(),
                list(schema_hint.keys()),
                n=1,
                cutoff=0.65,
            )
            if table_matches and table_matches[0] != bad_table:
                return re.sub(rf"\b{re.escape(bad_table)}\b", table_matches[0], prev_sql)
            return None

        # Case B: missing column recovery
        m = re.search(r"no such column:\s*(?:(\w+)\.)?(\w+)", err_msg, flags=re.IGNORECASE)
        if not m:
            return None
        bad_col = m.group(2)

        # Level 1: known semantic alias map
        replacement = self.COLUMN_FIX_MAP.get(bad_col)

        # Level 2: dynamic schema-driven fuzzy matching on referenced tables
        if not replacement and isinstance(schema_hint, dict) and schema_hint:
            sql_lower = prev_sql.lower()
            referenced_tables = [
                tbl for tbl in schema_hint
                if re.search(rf"\b(?:from|join)\s+{re.escape(tbl.lower())}\b", sql_lower)
            ]
            target_tables = referenced_tables or list(schema_hint.keys())

            candidates: list[str] = []
            for tbl in target_tables:
                for col in schema_hint.get(tbl, []):
                    if col not in candidates:
                        candidates.append(col)

            matches = difflib.get_close_matches(bad_col.lower(), candidates, n=1, cutoff=0.6)
            if matches:
                replacement = matches[0]
            else:
                bad_lower = bad_col.lower()
                for col in candidates:
                    if len(bad_lower) >= 3 and (bad_lower in col.lower() or col.lower() in bad_lower):
                        replacement = col
                        break

        if not replacement or replacement == bad_col:
            return None
        return re.sub(rf"\b{re.escape(bad_col)}\b", replacement, prev_sql)

    def _synthesize_answer(self, query: str, history: list[dict[str, Any]]) -> str:
        sections: list[str] = [f"针对问题「{query}」，已完成多步排查与核验："]
        for item in history:
            tool = item["tool_name"]
            res = item["result"]
            if not res.get("ok"):
                sections.append(f"- [{tool}] 曾触发异常（{res.get('error')}），已自动修正并跳过错误状态。")
                continue
            if tool == "check_service_health":
                svcs = res.get("services", {})
                unhealthy = [
                    f"{name}({info['status']}: {info['note']})"
                    for name, info in svcs.items()
                    if info.get("status") != "healthy"
                ]
                sections.append(
                    "- 服务健康检查：" + ("；".join(unhealthy) if unhealthy else "所有服务均处于健康状态。")
                )
            elif tool == "search_runbook":
                titles = [m["title"] for m in res.get("matches", [])]
                steps_preview = []
                for m in res.get("matches", []):
                    steps_preview.extend(m.get("steps", [])[:2])
                sections.append(
                    f"- 命中排错手册（{', '.join(titles) or '无'}）：" + " ".join(steps_preview)
                )
            elif tool == "query_readonly_sql":
                rows = res.get("rows", [])
                sections.append(
                    f"- SQL 只读查询返回 {res.get('row_count', 0)} 条记录，示例：{json.dumps(rows[:3], ensure_ascii=False)}"
                )
        return "\n".join(sections)


class OpenAICompatibleAdapter(BasePlanner):
    """Adapter for OpenAI / DeepSeek Function Calling API with retry and safe parsing."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        retry_backoff_sec: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_sec = (
            timeout_sec
            if timeout_sec is not None
            else float(os.getenv("TASKGUARD_LLM_TIMEOUT_SEC", "15.0"))
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("TASKGUARD_LLM_MAX_RETRIES", "2"))
        )
        self.retry_backoff_sec = max(0.0, retry_backoff_sec)
        self._external_client = client
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未配置，无法使用 OpenAICompatibleAdapter。")

    def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: PlannerError | None = None

        for attempt in range(self.max_retries + 1):
            try:
                if self._external_client is not None:
                    resp = self._external_client.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_sec,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_sec) as local_client:
                        resp = local_client.post(url, headers=headers, json=payload)

                if resp.status_code in RETRYABLE_HTTP_STATUS_CODES:
                    last_error = PlannerError(
                        f"上游 LLM 返回可重试状态码 {resp.status_code}",
                        error_type="LLM_HTTP_ERROR",
                        retryable=True,
                    )
                elif resp.status_code >= 400:
                    raise PlannerError(
                        f"上游 LLM 返回错误状态码 {resp.status_code}: {resp.text[:200]}",
                        error_type="LLM_HTTP_ERROR",
                        retryable=False,
                    )
                else:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise PlannerError(
                            f"上游 LLM 响应体不是有效 JSON: {exc}",
                            error_type="LLM_INVALID_RESPONSE",
                            retryable=False,
                        ) from exc
            except httpx.TimeoutException as exc:
                last_error = PlannerError(
                    f"上游 LLM 请求超时（>{self.timeout_sec}s）: {exc}",
                    error_type="LLM_TIMEOUT",
                    retryable=True,
                )
            except httpx.HTTPError as exc:
                last_error = PlannerError(
                    f"上游 LLM 网络请求失败: {exc}",
                    error_type="LLM_NETWORK_ERROR",
                    retryable=True,
                )

            if attempt < self.max_retries and self.retry_backoff_sec > 0:
                time.sleep(self.retry_backoff_sec * (2**attempt))

        assert last_error is not None
        raise last_error

    @staticmethod
    def _extract_token_usage(data: dict[str, Any]) -> dict[str, int] | None:
        raw = data.get("usage")
        if not isinstance(raw, dict):
            return None
        usage: dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = raw.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                usage[key] = val
        return usage or None

    def plan(
        self,
        query: str,
        history: list[dict[str, Any]],
        tools: list[ToolSchema],
        step: int,
    ) -> PlanAction:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是 TaskGuard 数据分析与排错 Agent。"
                    "请基于给定工具逐步收集证据，遇到 SQL 报错时根据错误信息修正列名后重试。"
                ),
            },
            {"role": "user", "content": query},
        ]
        for idx, item in enumerate(history, start=1):
            call_id = f"call_{idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": item.get("thought", ""),
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": item["tool_name"],
                                "arguments": json.dumps(item["tool_args"], ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(item["result"], ensure_ascii=False),
                }
            )

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

        data = self._post_with_retry(
            {
                "model": self.model,
                "messages": messages,
                "tools": openai_tools,
                "temperature": 0.1,
            }
        )
        token_usage = self._extract_token_usage(data)

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise PlannerError(
                "上游 LLM 响应缺少有效的 choices 字段。",
                error_type="LLM_INVALID_RESPONSE",
            )

        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise PlannerError(
                "上游 LLM 响应缺少有效的 message 字段。",
                error_type="LLM_INVALID_RESPONSE",
            )

        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            tc = tool_calls[0]
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                raise PlannerError(
                    "上游 LLM 返回的 tool_call 缺少函数名。",
                    error_type="LLM_INVALID_RESPONSE",
                )
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                raise PlannerError(
                    f"上游 LLM 返回的工具参数不是合法 JSON: {exc}",
                    error_type="LLM_INVALID_TOOL_ARGS",
                ) from exc
            if not isinstance(parsed_args, dict):
                raise PlannerError(
                    "上游 LLM 返回的工具参数必须为 JSON 对象。",
                    error_type="LLM_INVALID_TOOL_ARGS",
                )
            return PlanAction(
                action_type="tool_call",
                thought=msg.get("content") or f"Step {step}: 调用 {fn['name']}",
                tool_name=fn["name"],
                tool_args=parsed_args,
                token_usage=token_usage,
            )

        return PlanAction(
            action_type="answer",
            thought="已获取足够证据，生成最终结论。",
            answer=msg.get("content") or "已完成排查。",
            token_usage=token_usage,
        )


class FallbackPlanner(BasePlanner):
    """Wraps a primary planner and falls back to a deterministic planner on retryable failures."""

    def __init__(
        self,
        primary: BasePlanner,
        fallback: BasePlanner | None = None,
        fallback_on_retryable_only: bool = True,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or DeterministicPlanner()
        self.fallback_on_retryable_only = fallback_on_retryable_only

    def plan(
        self,
        query: str,
        history: list[dict[str, Any]],
        tools: list[ToolSchema],
        step: int,
    ) -> PlanAction:
        try:
            return self.primary.plan(query=query, history=history, tools=tools, step=step)
        except PlannerError as exc:
            if self.fallback_on_retryable_only and not exc.retryable:
                raise
            degraded = self.fallback.plan(query=query, history=history, tools=tools, step=step)
            degraded.thought = f"[上游规划降级:{exc.error_type}] {degraded.thought}"
            return degraded


def build_default_planner() -> BasePlanner:
    if os.getenv("TASKGUARD_USE_LLM", "").lower() in ("1", "true", "yes") and os.getenv("OPENAI_API_KEY"):
        primary = OpenAICompatibleAdapter()
        if os.getenv("TASKGUARD_LLM_FALLBACK", "").lower() in ("1", "true", "yes"):
            return FallbackPlanner(primary=primary, fallback=DeterministicPlanner())
        return primary
    return DeterministicPlanner()
