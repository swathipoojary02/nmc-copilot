"""Telemetry historian on PostgreSQL (SQLite fallback for tests/offline).

Shows: schema design (time-series + alarms), parameterised SQL, analytic SQL
(window functions) and a *guarded* read-only SQL tool the agent can call.
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.models import Alarm, Telemetry

SCHEMA = """
CREATE TABLE IF NOT EXISTS ups_units (
    ups_id      TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    site        TEXT NOT NULL,
    battery_age_months INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS telemetry (
    ups_id TEXT NOT NULL,
    ts     TIMESTAMP NOT NULL,
    input_voltage REAL, input_frequency REAL, output_load_pct REAL,
    output_source TEXT, battery_status TEXT, battery_charge_pct REAL,
    battery_voltage REAL, battery_temp_c REAL, runtime_remaining_min REAL,
    seconds_on_battery INTEGER,
    PRIMARY KEY (ups_id, ts)
);
CREATE TABLE IF NOT EXISTS alarms (
    ups_id TEXT NOT NULL, ts TIMESTAMP NOT NULL, code TEXT NOT NULL,
    severity TEXT NOT NULL, message TEXT NOT NULL, cleared BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_alarms_ups_ts ON alarms (ups_id, ts);
"""

ALLOWED_TABLES = {"telemetry", "alarms", "ups_units"}
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|attach|pragma|vacuum|call|exec|do)\b",
    re.IGNORECASE,
)


def _ts(value: datetime | str) -> str:
    """Normalise to naive-UTC 'YYYY-MM-DD HH:MM:SS' so SQLite string compare and PG casts both work."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.strftime("%Y-%m-%d %H:%M:%S")


class UnsafeSQLError(ValueError):
    pass


def validate_readonly_sql(sql: str, max_rows: int = 200) -> str:
    """Guardrail for LLM-generated SQL: single SELECT/WITH, allow-listed tables, forced LIMIT."""
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise UnsafeSQLError("multiple statements are not allowed")
    if "--" in s or "/*" in s:
        raise UnsafeSQLError("comments are not allowed")
    if not re.match(r"^(select|with)\b", s, re.IGNORECASE):
        raise UnsafeSQLError("only SELECT queries are allowed")
    if _FORBIDDEN.search(s):
        raise UnsafeSQLError("write/DDL keywords are not allowed")
    tables = {t.lower() for t in re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w\.]*)", s, re.IGNORECASE)}
    ctes = {c.lower() for c in re.findall(r"\b([a-zA-Z_]\w*)\s+as\s*\(", s, re.IGNORECASE)}
    unknown = tables - ALLOWED_TABLES - ctes
    if unknown:
        raise UnsafeSQLError(f"table(s) not allowed: {sorted(unknown)}")
    m = re.search(r"\blimit\s+(\d+)\s*$", s, re.IGNORECASE)
    if m:
        if int(m.group(1)) > max_rows:
            s = s[: m.start()] + f"LIMIT {max_rows}"
    else:
        s = f"{s} LIMIT {max_rows}"
    return s


class TelemetryRepo:
    def __init__(self, url: str | None = None):
        self.url = url or settings.database_url
        self.is_pg = self.url.startswith("postgres")
        if not self.is_pg:
            path = self.url.replace("sqlite:///", "") or ":memory:"
            self._sqlite = sqlite3.connect(path, check_same_thread=False)
            self._sqlite.row_factory = sqlite3.Row

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        if self.is_pg:
            import psycopg  # lazy: only needed with Postgres
            from psycopg.rows import dict_row
            with psycopg.connect(self.url, row_factory=dict_row) as conn:
                yield conn
        else:
            yield self._sqlite
            self._sqlite.commit()

    def _sql(self, sql: str) -> str:
        # write SQL once with :named params; translate to psycopg's %(named)s
        return re.sub(r":(\w+)", r"%(\1)s", sql) if self.is_pg else sql

    def init_schema(self) -> None:
        with self._conn() as c:
            for stmt in filter(None, (s.strip() for s in SCHEMA.split(";"))):
                c.execute(stmt)

    def upsert_unit(self, ups_id: str, model: str, site: str, battery_age_months: int) -> None:
        sql = ("INSERT INTO ups_units VALUES (:ups_id, :model, :site, :age) "
               "ON CONFLICT (ups_id) DO UPDATE SET model=excluded.model, site=excluded.site, "
               "battery_age_months=excluded.battery_age_months")
        with self._conn() as c:
            c.execute(self._sql(sql), {"ups_id": ups_id, "model": model, "site": site, "age": battery_age_months})

    def insert_telemetry(self, rows: list[Telemetry]) -> None:
        sql = self._sql(
            "INSERT INTO telemetry VALUES (:ups_id, :ts, :input_voltage, :input_frequency, :output_load_pct, "
            ":output_source, :battery_status, :battery_charge_pct, :battery_voltage, :battery_temp_c, "
            ":runtime_remaining_min, :seconds_on_battery) ON CONFLICT DO NOTHING")
        with self._conn() as c:
            cur = c.cursor()
            cur.executemany(sql, [{**r.model_dump(mode="json"), "ts": _ts(r.ts)} for r in rows])

    def insert_alarms(self, alarms: list[Alarm]) -> None:
        sql = self._sql("INSERT INTO alarms VALUES (:ups_id, :ts, :code, :severity, :message, :cleared)")
        with self._conn() as c:
            cur = c.cursor()
            cur.executemany(sql, [{**a.model_dump(mode="json"), "ts": _ts(a.ts)} for a in alarms])

    def query(self, sql: str, params: dict | None = None) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(self._sql(sql), params or {})
            return [dict(r) for r in cur.fetchall()]

    # ---------------------------------------------------------- domain queries
    def latest(self, ups_id: str) -> dict | None:
        rows = self.query("SELECT * FROM telemetry WHERE ups_id = :u ORDER BY ts DESC LIMIT 1", {"u": ups_id})
        return rows[0] if rows else None

    def alarms(self, ups_id: str | None = None, active_only: bool = False, limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM alarms WHERE (CAST(:u AS TEXT) IS NULL OR ups_id = :u)"
        if active_only:
            sql += " AND cleared = FALSE"
        sql += " ORDER BY ts DESC LIMIT :n"
        return self.query(sql, {"u": ups_id, "n": limit})

    def transfers_to_battery(self, ups_id: str) -> list[dict]:
        """Window function: find rows where source changes normal -> battery."""
        sql = """
        WITH s AS (
          SELECT ups_id, ts, output_source, input_voltage, input_frequency,
                 LAG(output_source) OVER (PARTITION BY ups_id ORDER BY ts) AS prev_source
          FROM telemetry WHERE ups_id = :u)
        SELECT ups_id, ts, input_voltage, input_frequency FROM s
        WHERE output_source = 'battery' AND prev_source <> 'battery' ORDER BY ts
        """
        return self.query(sql, {"u": ups_id})

    def window(self, ups_id: str, start: datetime | str, end: datetime | str) -> list[dict]:
        return self.query(
            "SELECT * FROM telemetry WHERE ups_id = :u AND ts BETWEEN :a AND :b ORDER BY ts",
            {"u": ups_id, "a": _ts(start), "b": _ts(end)},
        )

    def battery_health(self, ups_id: str) -> dict:
        rows = self.query(
            """SELECT u.battery_age_months AS age, AVG(t.battery_temp_c) AS avg_temp,
                      MAX(t.battery_temp_c) AS max_temp, MIN(t.runtime_remaining_min) AS min_runtime,
                      AVG(t.output_load_pct) AS avg_load
               FROM telemetry t JOIN ups_units u ON u.ups_id = t.ups_id
               WHERE t.ups_id = :u GROUP BY u.battery_age_months""", {"u": ups_id})
        return rows[0] if rows else {}

    def safe_select(self, sql: str) -> list[dict]:
        return self.query(validate_readonly_sql(sql))
