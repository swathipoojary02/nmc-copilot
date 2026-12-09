"""Apache Airflow DAG (TaskFlow API): nightly knowledge refresh + evaluation gate.

  sync_manuals_to_s3 -> start_kb_ingestion -> wait_kb -> reindex_qdrant -> run_evals -> notify
Batch/scheduled work belongs in Airflow; event-driven alarm handling belongs in n8n/Zapier.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta

try:  # Airflow 3
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task

PROJECT = "/opt/ups-copilot"


@dag(schedule="0 2 * * *", start_date=datetime(2026, 11, 1), catchup=False, max_active_runs=1,
     default_args={"retries": 2, "retry_delay": timedelta(minutes=5)}, tags=["genai", "ups"])
def ups_copilot_nightly():

    @task
    def sync_manuals_to_s3() -> int:
        from pathlib import Path

        import boto3
        s3, n = boto3.client("s3"), 0
        for p in Path(f"{PROJECT}/docs/corpus").glob("*.md"):
            s3.upload_file(str(p), "ups-copilot-kb", f"manuals/{p.name}")
            n += 1
        return n

    @task
    def start_kb_ingestion(_: int) -> str:
        import os

        import boto3
        job = boto3.client("bedrock-agent").start_ingestion_job(
            knowledgeBaseId=os.environ["BEDROCK_KB_ID"], dataSourceId=os.environ["BEDROCK_KB_DS_ID"])
        return job["ingestionJob"]["ingestionJobId"]

    @task.sensor(poke_interval=60, timeout=3600, mode="reschedule")
    def wait_kb(job_id: str):
        import os

        import boto3
        from airflow.sensors.base import PokeReturnValue
        status = boto3.client("bedrock-agent").get_ingestion_job(
            knowledgeBaseId=os.environ["BEDROCK_KB_ID"], dataSourceId=os.environ["BEDROCK_KB_DS_ID"],
            ingestionJobId=job_id)["ingestionJob"]["status"]
        if status == "FAILED":
            raise RuntimeError("KB ingestion failed")
        return PokeReturnValue(is_done=status == "COMPLETE")

    @task
    def reindex_qdrant() -> None:
        subprocess.run(["python", "-m", "scripts.ingest"], cwd=PROJECT, check=True,
                       env={"VECTOR_BACKEND": "qdrant", "PATH": "/usr/local/bin:/usr/bin"})

    @task
    def run_evals() -> dict:
        proc = subprocess.run(["python", "-m", "evals.run_evals"], cwd=PROJECT, capture_output=True, text=True)
        report = json.load(open(f"{PROJECT}/eval_report.json"))["summary"]
        if proc.returncode != 0:
            raise RuntimeError(f"quality gate failed: {report}")
        return report

    @task
    def notify(summary: dict) -> None:
        print("nightly eval OK:", summary)  # replace with SlackWebhookOperator / SNS

    notify(run_evals()) << reindex_qdrant() << wait_kb(start_kb_ingestion(sync_manuals_to_s3()))


ups_copilot_nightly()
