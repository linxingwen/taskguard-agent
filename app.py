from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from taskguard.db import DEFAULT_DB_PATH, init_db
from taskguard.engine import TaskGuardEngine
from taskguard.schemas import AgentRequest, AgentResponse
from taskguard.tools import ToolRegistry

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not DEFAULT_DB_PATH.exists():
        init_db(DEFAULT_DB_PATH)
    yield


app = FastAPI(
    title="TaskGuard Agent",
    description="带安全沙箱、报错自愈与全流程 Trace 的数据分析与排错 Agent",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_registry = ToolRegistry(DEFAULT_DB_PATH)
_engine = TaskGuardEngine(registry=_registry, default_max_steps=5)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "tools": [t.name for t in _registry.list_schemas()]}


@app.get("/api/tools")
def list_tools():
    return {"tools": [t.model_dump() for t in _registry.list_schemas()]}


@app.post("/api/run", response_model=AgentResponse)
def run_agent(req: AgentRequest) -> AgentResponse:
    if not DEFAULT_DB_PATH.exists():
        init_db(DEFAULT_DB_PATH)
    return _engine.run(query=req.query, max_steps=req.max_steps)
