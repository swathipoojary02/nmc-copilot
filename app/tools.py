"""Domain tools - plain Python functions, shared by:
  * the MCP server (mcp_server/server.py)  -> any MCP client / Claude Desktop
  * Strands agents (app/agents/)            -> via MCPClient or directly
  * the deterministic offline pipeline      -> tests & CI

Principle: tools compute FACTS deterministically (SQL, rules); the LLM only
plans and narrates. That keeps answers grounded and evaluable.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache

from app.data.telemetry_repo import TelemetryRepo
from app.devices import simulator as sim
from app.guardrails.policy import sanitize_tool_output
from app.models import FailurePrediction, Severity, Telemetry


class Fleet:
    def __init__(self, repo: TelemetryRepo, start: datetime | None = None, minutes: int = 120):
        self.repo = repo
        self.units = {u.ups_id: u for u in sim.default_fleet()}
        self.start = start or (sim.utcnow_floor() - timedelta(minutes=minutes))
        self.minutes = minutes

    def seed(self) -> Fleet:
        self.repo.init_schema()
        if self.repo.query("SELECT COUNT(*) AS n FROM telemetry")[0]["n"] > 0:
            return self  # already seeded (shared Postgres across api/mcp containers)
        for u in self.units.values():
            self.repo.upsert_unit(u.ups_id, u.model, u.site, u.battery_age_months)
            rows, alarms = u.generate(self.start, self.minutes)
            self.repo.insert_telemetry(rows)
            self.repo.insert_alarms(alarms)
        return self


@lru_cache(maxsize=1)
def fleet() -> Fleet:
    return Fleet(TelemetryRepo()).seed()


def _check(ups_id: str) -> None:
    if ups_id not in fleet().units:
        raise ValueError(f"unknown ups_id '{ups_id}'. Known: {sorted(fleet().units)}")


def _latest_model(ups_id: str) -> Telemetry:
    row = fleet().repo.latest(ups_id)
    return Telemetry.model_validate({**row, "ts": datetime.fromisoformat(str(row["ts"])).replace(tzinfo=timezone.utc)})


# ----------------------------------------------------------------- tools
def list_ups() -> list[dict]:
    """List all UPS units with model and site."""
    return fleet().repo.query("SELECT * FROM ups_units ORDER BY ups_id")


def get_ups_status(ups_id: str) -> dict:
    """Latest telemetry for one UPS: input, output source, load, battery charge/temp/runtime."""
    _check(ups_id)
    return fleet().repo.latest(ups_id)


def list_alarms(ups_id: str | None = None, active_only: bool = False) -> list[dict]:
    """Alarm log (most recent first). Alarm messages are sanitised as untrusted data."""
    if ups_id:
        _check(ups_id)
    rows = fleet().repo.alarms(ups_id, active_only)
    return [{**r, "message": sanitize_tool_output(r["message"])} for r in rows]


def snmp_walk(ups_id: str, oid_prefix: str = sim.UPS_MIB) -> list[dict]:
    """SNMP walk of the UPS-MIB (RFC 1628) on the unit's NMC."""
    _check(ups_id)
    snap = fleet().units[ups_id].snapshot(_latest_model(ups_id), len(list_alarms(ups_id, True)))
    names = {v: k for k, v in sim.OIDS.items()}
    return [{"oid": o, "name": names.get(o, "?"), "value": v} for o, v in sim.snmp_walk(snap, oid_prefix)]


def modbus_read(ups_id: str, address: int = 0, count: int = 9) -> dict:
    """Read holding registers (FC 0x03) from the NMC's Modbus TCP map and decode them."""
    _check(ups_id)
    regs = sim.modbus_read(sim.modbus_registers(_latest_model(ups_id)), address, count)
    return {"address": address, "registers": regs, "decoded": sim.decode_registers(regs, address)}


def explain_transfer(ups_id: str, lookback_min: int = 10) -> dict:
    """Evidence for 'why did this UPS go to battery/bypass?': transfer events, input
    conditions in the minutes before, and alarms raised around each transfer."""
    _check(ups_id)
    repo = fleet().repo
    events = []
    for t in repo.transfers_to_battery(ups_id):
        ts = datetime.fromisoformat(str(t["ts"]))
        before = repo.window(ups_id, ts - timedelta(minutes=lookback_min), ts)
        alarms = [a for a in repo.alarms(ups_id, limit=500)
                  if abs((datetime.fromisoformat(str(a["ts"])) - ts).total_seconds()) <= lookback_min * 60]
        volts = [r["input_voltage"] for r in before if r["output_source"] != "battery"]
        events.append({
            "transfer_ts": str(ts), "to": "battery",
            "input_voltage_before": volts[-5:], "min_input_voltage_before": min(volts) if volts else None,
            "input_frequency_at_transfer": t["input_frequency"],
            "alarms": [{"ts": a["ts"], "code": a["code"], "message": a["message"]} for a in alarms],
        })
    bypass = repo.query("SELECT ts, output_load_pct FROM telemetry WHERE ups_id=:u AND output_source='bypass' "
                        "ORDER BY ts LIMIT 1", {"u": ups_id})
    if bypass:
        events.append({"transfer_ts": str(bypass[0]["ts"]), "to": "bypass",
                       "load_pct_at_transfer": bypass[0]["output_load_pct"],
                       "alarms": [a for a in list_alarms(ups_id) if a["code"] in ("OUTPUT_OVERLOAD", "ON_BYPASS")]})
    return {"ups_id": ups_id, "transfers": events}


def predict_battery_risk(ups_id: str) -> dict:
    """Rule-based battery failure risk from age, temperature and runtime (explainable baseline;
    swap in a trained model later)."""
    _check(ups_id)
    h = fleet().repo.battery_health(ups_id)
    reasons, score = [], 0
    if h.get("age", 0) >= 48:
        score += 2
        reasons.append(f"battery age {h['age']} months (>= 48, typical VRLA design life 3-5 yrs)")
    if (h.get("max_temp") or 0) > 35:
        score += 2
        reasons.append(f"max battery temp {h['max_temp']:.1f} C (> 35 C halves VRLA life per +8-10 C)")
    if (h.get("min_runtime") or 99) < 10:
        score += 1
        reasons.append(f"min runtime {h['min_runtime']:.1f} min (< 10 min)")
    risk = Severity.CRITICAL if score >= 3 else Severity.WARNING if score >= 1 else Severity.INFO
    days = {Severity.CRITICAL: 14, Severity.WARNING: 90, Severity.INFO: None}[risk]
    return FailurePrediction(ups_id=ups_id, component="battery", risk=risk, days_to_action=days,
                             rationale="; ".join(reasons) or "all battery indicators nominal").model_dump()


def query_telemetry_sql(sql: str) -> list[dict]:
    """Run a READ-ONLY SQL query on tables telemetry, alarms, ups_units (validated, LIMIT enforced)."""
    return fleet().repo.safe_select(sql)


def search_manuals(query: str, k: int = 4, product_line: str | None = None) -> list[dict]:
    """Hybrid search (BM25 + vector + rerank) over UPS/NMC manuals."""
    from app.rag.retriever import get_retriever
    hits = get_retriever().retrieve(query, k=k, flt={"product_line": product_line} if product_line else None)
    return [{"source": h.chunk.source, "chunk_id": h.chunk.chunk_id, "score": round(h.score, 4),
             "text": sanitize_tool_output(h.chunk.text)} for h in hits]


TOOLS = [list_ups, get_ups_status, list_alarms, snmp_walk, modbus_read, explain_transfer,
         predict_battery_risk, query_telemetry_sql, search_manuals]
