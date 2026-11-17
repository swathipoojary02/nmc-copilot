---
doc_type: configuration
product_line: [Galaxy VS, Galaxy VL, Galaxy VX]
---
# Network Management Card: SNMP and Modbus (synthetic training content)

> Synthetic sample written for this demo project. Not official vendor documentation.

## Overview
The network management card (NMC) connects the UPS to the network. It provides a web UI, SNMP for monitoring systems (NMS/DCIM), Modbus TCP for building management systems (BMS), email notifications and event logs.

## SNMP
### Versions
SNMPv1 and v2c use community strings sent in clear text. Prefer SNMPv3 with authentication (SHA) and privacy (AES) in production.

### Standard UPS-MIB (RFC 1628)
- upsBatteryStatus 1.3.6.1.2.1.33.1.2.1 : 1 unknown, 2 batteryNormal, 3 batteryLow, 4 batteryDepleted.
- upsSecondsOnBattery 1.3.6.1.2.1.33.1.2.2 : 0 when on mains.
- upsEstimatedMinutesRemaining 1.3.6.1.2.1.33.1.2.3.
- upsEstimatedChargeRemaining 1.3.6.1.2.1.33.1.2.4 : percent.
- upsInputVoltage 1.3.6.1.2.1.33.1.3.3.1.3 : RMS volts per input line.
- upsOutputSource 1.3.6.1.2.1.33.1.4.1 : 3 normal, 4 bypass, 5 battery.
- upsOutputPercentLoad 1.3.6.1.2.1.33.1.4.4.1.5.
- upsAlarmsPresent 1.3.6.1.2.1.33.1.6.1 : number of active alarms.

### Traps
Configure trap receivers so the NMS is notified immediately on events such as on-battery or battery low instead of waiting for the next poll.

## Modbus TCP
Modbus TCP listens on port 502. A BMS reads holding registers with function code 03. Values are scaled integers, for example voltage multiplied by 10. Reading an address outside the map returns exception code 02 (illegal data address). Restrict Modbus access to the BMS network because Modbus has no authentication.

## Security hardening
- Change default credentials and disable unused protocols (Telnet, FTP, SNMPv1).
- Use HTTPS and SNMPv3, keep NMC firmware up to date.
- Place NMCs on an isolated management VLAN.
