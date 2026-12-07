# TaskGuard Agent

带多层只读安全沙箱、Schema 驱动动态自愈、SSE 实时轨迹与独立审计回放的多步数据分析与排错 Agent 系统。

## 核心架构与特性

1. **多步状态机引擎 (`Planner → Tool Call → Verify → Answer`)**
   - 原生 Python 实现，支持 `max_steps` 步数上限与相同参数连续调用循环熔断（`LOOP_DETECTED`）。
   - 支持同步执行与 `iter_events` / `run_stream` 逐步流式事件推送。
2. **纵深安全护栏 (`taskguard/guardrails.py` + `taskguard/tools.py`)**
   - **输入层**：拦截显式 Prompt 注入、越狱绕过指令及空字节（`\x00`）。
   - **SQL 静态校验层**：拦截非 `SELECT/WITH`、写操作/DDL 关键字、注释符、分号多语句注入、超长 SQL、`sqlite_master`/`sqlite_schema` 系统表与 `pragma_*` 表值函数。
   - **SQLite 执行层**：只读 URI（`?mode=ro`）+ `PRAGMA query_only = ON;` + `set_progress_handler` VM 步数/耗时熔断 + `fetchmany` 结果集截断保护。
3. **Schema 驱动的动态 SQL 自愈**
   - 捕获 `no such column` / `no such table` 时自动附带白名单业务表 `schema_hint`，结合别名映射与模糊匹配自动修正列名及表名拼写并重试。
4. **独立审计持久化、遥测与控制台 (`taskguard/storage.py` + `static/index.html`)**
   - 执行记录落盘于物理隔离的 `data/taskguard_runs.db`，提供 `/api/run`、`/api/run/stream`（SSE）、`/api/runs`、`/api/runs/{run_id}`、`/api/schema`、`/api/metrics`、`/api/tools`、`/api/health` 接口与 `X-Request-ID`/`X-Run-ID` 请求追踪头。
5. **零付费 Key 全通 + OpenAI/DeepSeek 重试与降级适配**
   - 默认使用 `DeterministicPlanner` 离线运行；配置 `TASKGUARD_USE_LLM=true` 与 `OPENAI_API_KEY` 可切换至 `OpenAICompatibleAdapter`（内置 429/5xx 指数退避重试与 Token 统计），配合 `TASKGUARD_LLM_FALLBACK=true` 可在上游故障时自动降级至离线规划。

## 本地启动与验证

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 运行单元测试
python -m pytest -v

# 运行 31 题三维离线评测
python eval/run_eval.py

# 启动服务与控制台
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 可选环境变量

* `TASKGUARD_USE_LLM`：设为 `true` 启用外部兼容 OpenAI/DeepSeek 规划器（默认离线模式）。
* `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL`：外部推理接口鉴权与模型配置。
* `TASKGUARD_LLM_TIMEOUT_SEC` / `TASKGUARD_LLM_MAX_RETRIES`：上游超时（默认 `15.0`s）与最大重试次数（默认 `2`）。
* `TASKGUARD_LLM_FALLBACK`：设为 `true` 时，上游遇到可重试超时/5xx 自动降级为离线规划。
