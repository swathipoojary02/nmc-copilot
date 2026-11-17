"""Forward new UPS alarms to a webhook: n8n (workflows/n8n) or a Zapier "Catch Hook".

    python -m scripts.alarm_forwarder --webhook https://<n8n>/webhook/ups-alarm
    python -m scripts.alarm_forwarder --webhook https://hooks.zapier.com/hooks/catch/<id>/<key>/

Zapier Zap (no code): Webhooks by Zapier (Catch Hook) -> Filter (severity = critical)
  -> Webhooks by Zapier (POST {COPILOT_URL}/chat) -> Microsoft Teams / Gmail / Jira (create issue).
In a real site the trigger is the NMC itself (SNMP trap -> trap receiver, or NMC email/webhook).
"""
from __future__ import annotations

import argparse
import json
import urllib.request

from app import tools


def forward(webhook: str, severity: str | None = None, dry_run: bool = False) -> int:
    sent = 0
    for a in tools.list_alarms(active_only=False):
        if severity and a["severity"] != severity:
            continue
        payload = json.dumps({k: a[k] for k in ("ups_id", "ts", "code", "severity", "message")}, default=str)
        if dry_run:
            print(payload)
        else:
            req = urllib.request.Request(webhook, data=payload.encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        sent += 1
    return sent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--webhook", required=True)
    ap.add_argument("--severity", choices=["info", "warning", "critical"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    print("forwarded", forward(a.webhook, a.severity, a.dry_run), "alarms")
