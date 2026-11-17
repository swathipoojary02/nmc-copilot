---
doc_type: maintenance
product_line: [Galaxy VS, Galaxy VL, Galaxy VX]
---
# Battery Health and Maintenance (synthetic training content)

> Synthetic sample written for this demo project. Not official vendor documentation.

## Battery life expectancy
Valve-regulated lead-acid (VRLA) batteries are usually designed for 3 to 5 years in service at 20-25 C. Lithium-ion battery systems usually last 10 years or more and include a battery management system (BMS).

## Effect of temperature
As a rule of thumb, every 8-10 C above 25 C roughly halves VRLA service life. Keep the battery room between 20 C and 25 C.

## Signs that a battery needs replacement
- Self-test reports degraded capacity (BATTERY_REPLACE_SOON).
- Runtime at the same load is much lower than at commissioning.
- Battery temperature repeatedly above 35 C.
- Battery age above 4 years for VRLA.

## Predictive maintenance
Combine battery age, temperature history, number of discharges and runtime trend into a risk score. Plan replacement before runtime drops below the site's minimum autonomy target, for example 10 minutes.

## Runtime remaining
Estimated runtime depends on battery charge, battery health and the output load. Halving the load roughly more than doubles the runtime because battery efficiency improves at lower discharge currents.
