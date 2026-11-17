"""FastAPI service.  uvicorn app.api:app --reload --port 8000  ->  /docs for Swagger."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from app import tools
from app.agents.copilot import Copilot
from app.config import settings
from app.models import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="UPS Copilot", version="1.0.0",
              description="GenAI copilot for 3-phase UPS fleets: RAG + MCP tools + agents")
_copilot: Copilot | None = None


def copilot() -> Copilot:
    global _copilot
    if _copilot is None:
        _copilot = Copilot()
    return _copilot


@app.middleware("http")
async def request_id_and_latency(request: Request, call_next):
    rid = request.headers.get("x-request-id", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    log.info("rid=%s %s %s %s %.1fms", rid, request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": settings.llm_provider, "vector_backend": settings.vector_backend}


@app.get("/ups")
def list_ups() -> list[dict]:
    return tools.list_ups()


@app.get("/ups/{ups_id}/status")
def status(ups_id: str) -> dict:
    try:
        return tools.get_ups_status(ups_id)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/ups/{ups_id}/alarms")
def alarms(ups_id: str, active_only: bool = False) -> list[dict]:
    try:
        return tools.list_alarms(ups_id, active_only)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/ups/{ups_id}/snmp")
def snmp(ups_id: str) -> list[dict]:
    return tools.snmp_walk(ups_id)


@app.get("/ups/{ups_id}/battery-risk")
def battery_risk(ups_id: str) -> dict:
    return tools.predict_battery_risk(ups_id)


class SearchRequest(BaseModel):
    query: str
    k: int = 4
    product_line: str | None = None


@app.post("/search")
def search(req: SearchRequest) -> list[dict]:
    return tools.search_manuals(req.query, req.k, req.product_line)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return copilot().chat(req)
