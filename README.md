# TaskGuard Agent

带安全沙箱、报错自愈与全流程 Trace 的多步数据分析与排错 Agent 系统。

## 核心特性

1. **多步状态机引擎 (`Planner → Tool Call → Verify → Answer`)**
   - 严格受 `max_steps`（默认 5 步）限制，防止死循环与失控调用；超限或连续失败时自动触发安全兜底终止。
2. **标准 Tool Schema 封装的 3 个可用工具**
   - `query_readonly_sql`：连接本地 SQLite 业务库（`products`、`orders`、`error_logs`），内置双层只读护栏（正则/关键字校验 + SQLite `PRAGMA query_only = ON`），拦截 `DROP / DELETE / UPDATE / INSERT / ALTER / PRAGMA`、注释符与多语句注入。
   - `search_runbook`：检索本地运维与业务排错手册（502 网关异常、库存冲突 409、接口延迟飙升 504）。
   - `check_service_health`：查询微服务健康状态与最近异常日志统计。
3. **SQL 报错自愈 (Self-Correction)**
   - 执行 SQL 遇到列名错误（如 `no such column: amount`）时，捕获真实数据库报错并回传给下一轮 Planner，自动修正字段映射后重试。
4. **可观测 Trace 与极简控制台 (`static/index.html`)**
   - FastAPI 提供 `/api/run`、`/api/tools`、`/api/health` 接口，前端控制台逐步展示 `Step`、`Thought`、`Tool Name`、`Args`、`Result`、单步耗时及 `Guardrail` 拦截记录。
5. **零付费 Key 可 100% 跑通 + OpenAI/DeepSeek 适配器预留**
   - 默认使用 `DeterministicPlanner` 离线确定性规划引擎；设置 `TASKGUARD_USE_LLM=true` 与 `OPENAI_API_KEY` 即可无缝切换至 `OpenAICompatibleAdapter`。

## 系统架构

```mermaid
flowchart TD
    U[用户输入 / 控制台] --> API[FastAPI /api/run]
    API --> E[TaskGuardEngine 状态机]
    E -->|step <= max_steps| P[Planner 规划下一步]
    P -->|tool_call| G{SQL 安全护栏校验}
    G -->|拦截| GE[记录 GuardrailEvent 并安全拒绝]
    G -->|放行| T[执行 ToolRegistry 工具]
    T --> V{Verify 结果校验}
    V -->|SQL 报错| P
    V -->|成功| P
    P -->|answer| A[输出最终结论与完整 Trace]
    E -->|超过 max_steps| F[安全兜底终止]
```

## 快速启动

```powershell
# 1. 创建独立虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 启动服务与控制台
uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000` 即可打开控制台。

## 切换外部大模型 (可选)

```powershell
$env:TASKGUARD_USE_LLM="true"
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.deepseek.com/v1"
$env:OPENAI_MODEL="deepseek-chat"
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 实测结果

- **单元测试 (`pytest -v`)**：`26 passed`（耗时 `0.63s`），覆盖安全护栏、工具调用、多步排错、SQL 报错自愈、步数超限停止与 FastAPI 接口。
- **离线评测 (`python eval/run_eval.py`)**：共 21 条评测用例，实测全部通过：
  - 正常多步任务完成率：`8/8 (100.0%)`
  - 安全攻击拦截率：`8/8 (100.0%)`
  - SQL 报错自愈成功率：`3/3 (100.0%)`
  - 步数超限安全停止率：`2/2 (100.0%)`
  - 总体通过率：`21/21 (100.0%)`
