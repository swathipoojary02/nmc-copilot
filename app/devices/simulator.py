"""3-phase UPS + Network Management Card (NMC) simulator.

Exposes the same data three ways, like a real NMC does:
  * SNMP  -> standard UPS-MIB (RFC 1628) OIDs        (see snmp_get / snmp_walk)
  * Modbus-> holding registers (EXAMPLE map below)   (see modbus_read)
  * Telemetry/alarms rows for the historian (Postgres)

NOTE: the Modbus register map is an illustrative example for training only;
it is NOT a vendor register map. The SNMP OIDs follow the public RFC 1628.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from app.models import Alarm, BatteryStatus, OutputSource, Severity, Telemetry

UPS_MIB = "1.3.6.1.2.1.33.1"
OIDS = {
    "upsBatteryStatus": f"{UPS_MIB}.2.1.0",
    "upsSecondsOnBattery": f"{UPS_MIB}.2.2.0",
    "upsEstimatedMinutesRemaining": f"{UPS_MIB}.2.3.0",
    "upsEstimatedChargeRemaining": f"{UPS_MIB}.2.4.0",
    "upsBatteryVoltage": f"{UPS_MIB}.2.5.0",          # 0.1 V DC
    "upsBatteryTemperature": f"{UPS_MIB}.2.7.0",      # degC
    "upsInputFrequency.1": f"{UPS_MIB}.3.3.1.2.1",    # 0.1 Hz
    "upsInputVoltage.1": f"{UPS_MIB}.3.3.1.3.1",      # RMS V
    "upsOutputSource": f"{UPS_MIB}.4.1.0",
    "upsOutputPercentLoad.1": f"{UPS_MIB}.4.4.1.5.1",
    "upsAlarmsPresent": f"{UPS_MIB}.6.1.0",
}
_OUTPUT_SOURCE_CODE = {OutputSource.NORMAL: 3, OutputSource.BYPASS: 4, OutputSource.BATTERY: 5, OutputSource.OTHER: 2}
_BATT_CODE = {BatteryStatus.UNKNOWN: 1, BatteryStatus.NORMAL: 2, BatteryStatus.LOW: 3, BatteryStatus.DEPLETED: 4}

# Example holding-register map: address -> (field, scale)
MODBUS_MAP = {
    0: ("input_voltage", 10),
    1: ("input_frequency", 100),
    2: ("output_load_pct", 10),
    3: ("battery_charge_pct", 10),
    4: ("battery_voltage", 10),
    5: ("battery_temp_c", 10),
    6: ("runtime_remaining_min", 1),
    7: ("output_source_code", 1),
    8: ("battery_status_code", 1),
}

SCENARIOS = ("normal", "utility_failure", "battery_aging", "overload", "high_temp")


@dataclass
class UPSUnit:
    ups_id: str
    model: str = "Galaxy VS"
    site: str = "DC-ATL-01"
    nominal_voltage: float = 400.0
    battery_age_months: int = 18
    scenario: str = "normal"
    seed: int = 7
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario}; choose from {SCENARIOS}")
        self._rng = random.Random(f"{self.ups_id}-{self.seed}")

    # ------------------------------------------------------------------ history
    def generate(self, start: datetime, minutes: int = 120) -> tuple[list[Telemetry], list[Alarm]]:
        """Generate 1-sample-per-minute telemetry plus alarms for a scenario."""
        rows: list[Telemetry] = []
        alarms: list[Alarm] = []
        charge, on_batt_s = 100.0, 0
        event_at = minutes // 2
        for i in range(minutes):
            ts = start + timedelta(minutes=i)
            v = self.nominal_voltage + self._rng.gauss(0, 2)
            f = 50.0 + self._rng.gauss(0, 0.02)
            load = 55 + 5 * math.sin(i / 15) + self._rng.gauss(0, 1)
            temp = 24 + self._rng.gauss(0, 0.3)
            src = OutputSource.NORMAL
            aging = 1.0 - min(self.battery_age_months, 60) / 120  # capacity factor

            if self.scenario == "utility_failure" and event_at - 3 <= i < event_at:
                v = self.nominal_voltage * (0.88 - 0.04 * (i - event_at + 3))  # sag precedes outage
                if i == event_at - 3:
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="INPUT_UNDERVOLTAGE",
                                        severity=Severity.WARNING, message="Input voltage below tolerance"))
            if self.scenario == "utility_failure" and event_at <= i < event_at + 12:
                v, f, src = 0.0, 0.0, OutputSource.BATTERY
                if i == event_at:
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="ON_BATTERY",
                                        severity=Severity.CRITICAL, message="UPS transferred to battery: input out of tolerance"))
            if self.scenario == "utility_failure" and i == event_at + 12:
                alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="ON_BATTERY", severity=Severity.CRITICAL,
                                    message="Input restored, UPS back to normal operation", cleared=True))

            if self.scenario == "overload" and i >= event_at:
                load = 108 + self._rng.gauss(0, 1)
                if i == event_at:
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="OUTPUT_OVERLOAD",
                                        severity=Severity.CRITICAL, message="Output load above 105% rated"))
                if i == event_at + 5:
                    src = OutputSource.BYPASS
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="ON_BYPASS",
                                        severity=Severity.CRITICAL, message="UPS transferred to static bypass"))
                if i > event_at + 5:
                    src = OutputSource.BYPASS

            if self.scenario == "high_temp":
                temp = 24 + max(0, i - event_at) * 0.4
                if i == event_at + 30:
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="BATTERY_HIGH_TEMP",
                                        severity=Severity.WARNING, message="Battery temperature above 35 C"))

            if self.scenario == "battery_aging":
                aging = 0.55
                if i == 5:
                    alarms.append(Alarm(ups_id=self.ups_id, ts=ts, code="BATTERY_REPLACE_SOON",
                                        severity=Severity.WARNING, message="Self-test: battery capacity degraded"))

            if src == OutputSource.BATTERY:
                on_batt_s += 60
                charge = max(0.0, charge - 100 * (load / 100) / (25 * aging))
            else:
                on_batt_s = 0
                charge = min(100.0, charge + 1.5)

            runtime = max(0.0, (charge / 100) * 25 * aging * (60 / max(load, 1)))
            batt_status = BatteryStatus.NORMAL
            if charge < 25 or (self.scenario == "battery_aging" and runtime < 10):
                batt_status = BatteryStatus.LOW
            rows.append(Telemetry(
                ups_id=self.ups_id, ts=ts, input_voltage=round(v, 1), input_frequency=round(f, 2),
                output_load_pct=round(load, 1), output_source=src, battery_status=batt_status,
                battery_charge_pct=round(charge, 1), battery_voltage=round(480 * (0.9 + 0.1 * charge / 100), 1),
                battery_temp_c=round(temp, 1), runtime_remaining_min=round(runtime, 1), seconds_on_battery=on_batt_s,
            ))
        return rows, alarms

    # --------------------------------------------------------- protocol views
    def snapshot(self, t: Telemetry, active_alarms: int = 0) -> dict[str, int]:
        """Current values as an SNMP agent would serve them (integers, MIB units)."""
        return {
            OIDS["upsBatteryStatus"]: _BATT_CODE[t.battery_status],
            OIDS["upsSecondsOnBattery"]: t.seconds_on_battery,
            OIDS["upsEstimatedMinutesRemaining"]: int(t.runtime_remaining_min),
            OIDS["upsEstimatedChargeRemaining"]: int(t.battery_charge_pct),
            OIDS["upsBatteryVoltage"]: int(t.battery_voltage * 10),
            OIDS["upsBatteryTemperature"]: int(t.battery_temp_c),
            OIDS["upsInputFrequency.1"]: int(t.input_frequency * 10),
            OIDS["upsInputVoltage.1"]: int(t.input_voltage),
            OIDS["upsOutputSource"]: _OUTPUT_SOURCE_CODE[t.output_source],
            OIDS["upsOutputPercentLoad.1"]: int(t.output_load_pct),
            OIDS["upsAlarmsPresent"]: active_alarms,
        }


def snmp_get(snapshot: dict[str, int], oid: str) -> int | None:
    return snapshot.get(oid.lstrip("."))


def snmp_walk(snapshot: dict[str, int], prefix: str = UPS_MIB) -> list[tuple[str, int]]:
    def key(o: str) -> list[int]:
        return [int(p) for p in o.split(".")]
    return sorted(((o, v) for o, v in snapshot.items() if o.startswith(prefix.lstrip("."))), key=lambda kv: key(kv[0]))


def modbus_registers(t: Telemetry) -> list[int]:
    values = {
        **t.model_dump(),
        "output_source_code": _OUTPUT_SOURCE_CODE[t.output_source],
        "battery_status_code": _BATT_CODE[t.battery_status],
    }
    return [int(round(values[name] * scale)) & 0xFFFF for _, (name, scale) in sorted(MODBUS_MAP.items())]


def modbus_read(registers: list[int], address: int, count: int) -> list[int]:
    """Function code 0x03 semantics: read `count` holding registers from `address`."""
    if address < 0 or count < 1 or address + count > len(registers):
        raise ValueError("Illegal data address (Modbus exception 0x02)")
    return registers[address:address + count]


def decode_registers(regs: list[int], address: int = 0) -> dict[str, float]:
    out = {}
    for i, raw in enumerate(regs):
        name, scale = MODBUS_MAP[address + i]
        out[name] = raw / scale
    return out


def default_fleet() -> list[UPSUnit]:
    return [
        UPSUnit("UPS-ATL-01", "Galaxy VS", "DC-ATL-01", scenario="utility_failure"),
        UPSUnit("UPS-ATL-02", "Galaxy VL", "DC-ATL-01", battery_age_months=52, scenario="battery_aging"),
        UPSUnit("UPS-MSP-01", "Galaxy VX", "DC-MSP-01", scenario="overload"),
        UPSUnit("UPS-SLC-01", "Galaxy VS", "DC-SLC-01", scenario="high_temp"),
        UPSUnit("UPS-DTW-01", "Galaxy VL", "DC-DTW-01", scenario="normal"),
    ]


def utcnow_floor() -> datetime:
    return datetime.now(timezone.utc).replace(second=0, microsecond=0)
