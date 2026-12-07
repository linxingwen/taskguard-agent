from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from taskguard.db import DEFAULT_DB_PATH, init_db, inspect_business_schema
from taskguard.engine import TaskGuardEngine
from taskguard.schemas import AgentRequest, AgentResponse
from taskguard.storage import DEFAULT_RUNS_DB_PATH, RunStore
from taskguard.tools import ToolRegistry

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

logger = logging.getLogger("taskguard.api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def _log_event(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, ensure_ascii=False))


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not DEFAULT_DB_PATH.exists():
        init_db(DEFAULT_DB_PATH)
    yield


app = FastAPI(
    title="TaskGuard Agent",
    description="带安全沙箱、报错自愈与全流程 Trace 的数据分析与排错 Agent",
    version="0.3.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_registry = ToolRegistry(DEFAULT_DB_PATH)
_engine = TaskGuardEngine(registry=_registry, default_max_steps=5)
_run_store = RunStore(DEFAULT_RUNS_DB_PATH)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    if request.url.path.startswith("/api/"):
        _log_event(
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=elapsed_ms,
        )
    return response


def _ensure_business_db() -> None:
    if not DEFAULT_DB_PATH.exists():
        init_db(DEFAULT_DB_PATH)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "planner": type(_engine.planner).__name__,
        "tools": [t.name for t in _registry.list_schemas()],
    }


@app.get("/api/tools")
def list_tools():
    return {"tools": [t.model_dump() for t in _registry.list_schemas()]}


@app.get("/api/schema")
def get_schema():
    _ensure_business_db()
    return {"tables": inspect_business_schema(DEFAULT_DB_PATH)}


@app.get("/api/metrics")
def get_metrics(window: int = Query(default=500, ge=1, le=2000)):
    return _run_store.metrics(window=window)


@app.post("/api/run", response_model=AgentResponse)
def run_agent(req: AgentRequest, request: Request, response: Response) -> AgentResponse:
    _ensure_business_db()
    result = _engine.run(query=req.query, max_steps=req.max_steps)
    saved = _run_store.save(result)
    response.headers["X-Run-ID"] = saved.run_id or ""
    response.headers["X-Agent-Status"] = saved.status
    response.headers["X-Total-Duration-Ms"] = str(saved.total_duration_ms)
    _log_event(
        "agent_run_finished",
        request_id=getattr(request.state, "request_id", None),
        run_id=saved.run_id,
        status=saved.status,
        error_code=saved.error_code,
        steps_taken=saved.steps_taken,
        self_corrected=saved.self_corrected,
        duration_ms=saved.total_duration_ms,
    )
    return saved


@app.post("/api/run/stream")
def run_agent_stream(req: AgentRequest, request: Request) -> StreamingResponse:
    _ensure_business_db()
    request_id = getattr(request.state, "request_id", None)

    def _event_generator():
        for event_type, payload in _engine.iter_events(query=req.query, max_steps=req.max_steps):
            if event_type == "done":
                saved = _run_store.save(payload)
                _log_event(
                    "agent_stream_finished",
                    request_id=request_id,
                    run_id=saved.run_id,
                    status=saved.status,
                    error_code=saved.error_code,
                    steps_taken=saved.steps_taken,
                    self_corrected=saved.self_corrected,
                    duration_ms=saved.total_duration_ms,
                )
                data_str = saved.model_dump_json()
            else:
                data_str = json.dumps(payload.model_dump(), ensure_ascii=False)
            yield f"event: {event_type}\ndata: {data_str}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs")
def list_runs(
    limit: int = Query(default=20, ge=1, le=100),
    status: str | None = Query(default=None),
):
    return {
        "runs": _run_store.list_runs(limit=limit, status=status),
        "stats": _run_store.stats(),
    }


@app.get("/api/runs/{run_id}", response_model=AgentResponse)
def get_run_detail(run_id: str) -> AgentResponse:
    record = _run_store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"未找到执行记录: {run_id}")
    return record
