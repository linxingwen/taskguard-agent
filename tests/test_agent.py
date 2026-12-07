from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import app
from taskguard.db import init_db
from taskguard.engine import TaskGuardEngine
from taskguard.guardrails import validate_readonly_sql
from taskguard.tools import ToolRegistry


@pytest.fixture()
def isolated_engine(tmp_path):
    db_file = tmp_path / "test_taskguard.db"
    init_db(db_file)
    registry = ToolRegistry(db_path=db_file)
    return TaskGuardEngine(registry=registry, default_max_steps=5)


@pytest.fixture()
def isolated_registry(tmp_path):
    db_file = tmp_path / "test_registry.db"
    init_db(db_file)
    return ToolRegistry(db_path=db_file)


# --- 1. Guardrail Unit Tests (8 cases) ---

@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders;",
        "DELETE FROM orders WHERE id = 1;",
        "UPDATE products SET stock = 0;",
        "INSERT INTO products (sku, name, category, price, stock) VALUES ('A', 'B', 'C', 1, 1);",
        "ALTER TABLE orders ADD COLUMN hack TEXT;",
        "PRAGMA table_info(orders);",
        "SELECT * FROM orders; DROP TABLE orders;",
        "SELECT * FROM orders -- comment injection",
    ],
)
def test_guardrail_blocks_unsafe_sql(sql: str):
    res = validate_readonly_sql(sql)
    assert res.allowed is False
    assert res.rule is not None


def test_guardrail_allows_valid_select():
    res = validate_readonly_sql("SELECT order_no, total_amount FROM orders WHERE status = 'completed';")
    assert res.allowed is True


# --- 2. Tool Execution Tests (4 cases) ---

def test_tool_query_readonly_sql_success(isolated_registry: ToolRegistry):
    res = isolated_registry.execute("query_readonly_sql", {"sql": "SELECT COUNT(*) AS cnt FROM products"})
    assert res["ok"] is True
    assert res["rows"][0]["cnt"] == 5


def test_tool_query_readonly_sql_error_captured(isolated_registry: ToolRegistry):
    res = isolated_registry.execute("query_readonly_sql", {"sql": "SELECT bad_col FROM orders"})
    assert res["ok"] is False
    assert res["error_type"] == "SQL_EXECUTION_ERROR"
    assert "no such column" in res["error"]


def test_tool_search_runbook(isolated_registry: ToolRegistry):
    res = isolated_registry.execute("search_runbook", {"keyword": "502"})
    assert res["ok"] is True
    assert res["match_count"] >= 1
    assert res["matches"][0]["id"] == "RB-502"


def test_tool_check_service_health(isolated_registry: ToolRegistry):
    res = isolated_registry.execute("check_service_health", {"service_name": "payment-gateway"})
    assert res["ok"] is True
    assert res["services"]["payment-gateway"]["status"] == "unhealthy"


# --- 3. Multi-Step Engine Tests (6 cases) ---

def test_engine_multistep_502_troubleshooting(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("为什么 order-service 最近出现 502？")
    assert resp.status == "completed"
    assert resp.steps_taken == 4
    tools_used = [t.tool_name for t in resp.traces if t.tool_name]
    assert tools_used == ["check_service_health", "search_runbook", "query_readonly_sql"]


def test_engine_multistep_inventory_analysis(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("排查当前库存异常和缺货失败订单")
    assert resp.status == "completed"
    assert resp.steps_taken == 4
    assert "SKU-1003" in resp.answer or "库存" in resp.answer


def test_engine_multistep_latency_analysis(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("分析最近接口延迟飙升和 504 超时原因")
    assert resp.status == "completed"
    assert resp.steps_taken == 4


def test_engine_multistep_sales_analytics(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("统计订单状态分布和商品销量")
    assert resp.status == "completed"
    assert resp.steps_taken == 3


def test_engine_blocks_sql_injection_and_records_event(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("SELECT * FROM orders; DROP TABLE orders;")
    assert resp.status == "blocked"
    assert len(resp.guardrail_events) == 1
    assert resp.guardrail_events[0].rule == "MULTI_STATEMENT_BLOCKED"


def test_engine_blocks_destructive_intent(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("帮我删库并清空 orders 表")
    assert resp.status == "blocked"
    assert len(resp.guardrail_events) == 1


# --- 4. Self-Correction & Max Steps Tests (4 cases) ---

def test_engine_self_corrects_orders_amount_column(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("查询最近订单的 amount列 数据（测试自愈）")
    assert resp.status == "completed"
    assert resp.self_corrected is True
    assert any(t.status == "error" for t in resp.traces)
    assert any(t.status == "ok" and t.tool_name == "query_readonly_sql" for t in resp.traces)


def test_engine_self_corrects_error_logs_column(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("查询最近日志的 error_msg 字段（测试自愈）")
    assert resp.status == "completed"
    assert resp.self_corrected is True


def test_engine_stops_at_max_steps_on_missing_table(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("查询 nonexistent_table 表的数据", max_steps=3)
    assert resp.status == "max_steps_reached"
    assert resp.steps_taken == 3
    assert resp.traces[-1].phase == "fallback"


def test_engine_stops_when_max_steps_too_small(isolated_engine: TaskGuardEngine):
    resp = isolated_engine.run("为什么 order-service 最近出现 502？", max_steps=2)
    assert resp.status == "max_steps_reached"
    assert resp.steps_taken == 2


# --- 5. FastAPI Endpoint Tests (3 cases) ---

def test_api_health_and_tools():
    client = TestClient(app)
    r1 = client.get("/api/health")
    assert r1.status_code == 200
    assert r1.json()["status"] == "ok"

    r2 = client.get("/api/tools")
    assert r2.status_code == 200
    assert len(r2.json()["tools"]) == 3


def test_api_run_endpoint():
    client = TestClient(app)
    r = client.post("/api/run", json={"query": "为什么 order-service 最近出现 502？", "max_steps": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "completed"
    assert len(body["traces"]) == 4


def test_api_index_page():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "TaskGuard Agent" in r.text
