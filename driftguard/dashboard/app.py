"""FastAPI dashboard for DriftGuard visualization."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from driftguard.core.config import get_settings
from driftguard.core.guard import DriftGuard, DriftGuardConfig
from driftguard.core.types import TaskObjective

log = logging.getLogger(__name__)

settings = get_settings()
guard: DriftGuard | None = None
active_connections: list[WebSocket] = []


class RunRequest(BaseModel):
    task_id: str
    task_type: str
    prompt: str
    success_criteria: list[str] = []
    forbidden_outputs: list[str] = []
    enable_perturbations: bool = True
    enable_correction: bool = True
    max_loops: int = 3


@asynccontextmanager
async def lifespan(app: FastAPI):
    global guard
    guard = DriftGuard(DriftGuardConfig())
    await guard.__aenter__()
    yield
    if guard:
        await guard.__aexit__(None, None, None)


app = FastAPI(
    title="DriftGuard Dashboard",
    description="Self-Monitoring & Drift-Correction Framework for LLM Reasoning",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="driftguard/dashboard/static"), name="static")
templates = Jinja2Templates(directory="driftguard/dashboard/templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/run")
async def run_driftguard(req: RunRequest):
    if not guard:
        return JSONResponse({"error": "Guard not initialized"}, status_code=500)

    objective = TaskObjective(
        task_id=req.task_id,
        task_type=req.task_type,
        prompt=req.prompt,
        success_criteria=req.success_criteria,
        forbidden_outputs=req.forbidden_outputs,
    )

    config = DriftGuardConfig(
        enable_perturbations=req.enable_perturbations,
        enable_correction=req.enable_correction,
        max_correction_loops=req.max_loops,
    )
    guard.config = config

    record = await guard.arun(objective)

    return {
        "run_id": record.run_id,
        "recovered": record.recovered,
        "perturbations": len(record.perturbations),
        "corrections": len(record.corrections),
        "final_drift": record.final_drift.to_dict() if record.final_drift else None,
        "initial_trace": record.initial_trace.to_text() if record.initial_trace else None,
        "final_trace": record.final_trace.to_text() if record.final_trace else None,
        "corrections_detail": [c.to_dict() for c in record.corrections],
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    active_connections.append(ws)
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        active_connections.remove(ws)


async def broadcast(event: dict[str, Any]):
    for ws in active_connections[:]:
        try:
            await ws.send_text(json.dumps(event))
        except Exception:
            active_connections.remove(ws)


def main():
    import uvicorn
    uvicorn.run(
        "driftguard.dashboard.app:app",
        host=settings.dashboard_host,
        port=settings.dashboard_port,
        reload=True,
    )


if __name__ == "__main__":
    main()