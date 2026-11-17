---
doc_type: troubleshooting
product_line: [Galaxy VS, Galaxy VL, Galaxy VX]
---
# Alarm Troubleshooting Guide (synthetic training content)

> Synthetic sample written for this demo project. Not official vendor documentation.

## ON_BATTERY
### Meaning
The UPS has transferred the critical load to the battery because the input (mains) supply is outside tolerance. The inverter keeps supplying the load from the DC bus while the rectifier is off.

### Common causes
- Utility outage or a blown upstream fuse or open input breaker.
- Input undervoltage (voltage sag) below the configured tolerance, typically -10% to -15% of nominal.
- Input frequency out of range, often caused by an unstable generator during start-up.
- Rectifier fault inside the UPS.

### How to confirm the root cause
Check the input voltage and frequency trend in the minutes before the transfer. A sag that progressively deepens before the transfer points to a utility problem. An INPUT_UNDERVOLTAGE alarm raised just before ON_BATTERY confirms that the input went out of tolerance. If input values were normal at transfer time, suspect a rectifier fault and open a service case.

### Recommended actions
- Verify upstream breaker and utility status; contact the facility electrician.
- Watch runtime remaining; start a graceful shutdown of IT loads if runtime falls below 5 minutes.
- If a generator is installed, verify it started and that its frequency is stable.

## INPUT_UNDERVOLTAGE
### Meaning
The RMS input voltage on one or more phases is below the low tolerance limit. Repeated undervoltage events shorten battery life because of frequent battery discharges.

## OUTPUT_OVERLOAD
### Meaning
Output load exceeds 100% of the rated kW or kVA. Above about 105% the UPS can only sustain the load for a limited time before transferring to static bypass.

### Recommended actions
- Identify recently added loads and rebalance across phases or UPS units.
- Do not keep the system on bypass: on bypass the load is not protected from mains disturbances.

## ON_BYPASS
### Meaning
The load is supplied directly from the bypass input through the static switch. Typical triggers are overload, inverter fault or over-temperature.

## BATTERY_HIGH_TEMP
### Meaning
Battery temperature is above 35 C. Check room cooling and battery cabinet fans. Sustained high temperature drastically shortens battery life.
