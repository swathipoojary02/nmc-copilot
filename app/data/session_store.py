"""Conversation memory in Amazon DynamoDB (in-memory fallback).

Table design (single-table, on-demand):
  PK  session_id (S)   SK  ts (N, epoch ms)   attrs: role, content, ttl
  TTL attribute `ttl` expires chat history after 7 days.
Access pattern: Query(PK = session_id, ScanIndexForward=False, Limit=N) -> last N turns.
"""
from __future__ import annotations

import time
from collections import defaultdict

from app.config import settings

TTL_SECONDS = 7 * 24 * 3600


class InMemorySessionStore:
    def __init__(self) -> None:
        self._data: dict[str, list[dict]] = defaultdict(list)

    def append(self, session_id: str, role: str, content: str) -> None:
        self._data[session_id].append({"role": role, "content": content, "ts": int(time.time() * 1000)})

    def history(self, session_id: str, limit: int = 10) -> list[dict]:
        return self._data[session_id][-limit:]


class DynamoSessionStore:
    def __init__(self, table_name: str | None = None, endpoint_url: str | None = None):
        import boto3  # lazy
        self._ddb = boto3.resource("dynamodb", region_name=settings.aws_region,
                                   endpoint_url=endpoint_url or settings.dynamodb_endpoint)
        self.table = self._ddb.Table(table_name or settings.sessions_table)

    def create_table_if_missing(self) -> None:
        client = self._ddb.meta.client
        if self.table.name in client.list_tables()["TableNames"]:
            return
        client.create_table(
            TableName=self.table.name,
            KeySchema=[{"AttributeName": "session_id", "KeyType": "HASH"},
                       {"AttributeName": "ts", "KeyType": "RANGE"}],
            AttributeDefinitions=[{"AttributeName": "session_id", "AttributeType": "S"},
                                  {"AttributeName": "ts", "AttributeType": "N"}],
            BillingMode="PAY_PER_REQUEST",
        )
        client.get_waiter("table_exists").wait(TableName=self.table.name)

    def append(self, session_id: str, role: str, content: str) -> None:
        now = int(time.time() * 1000)
        self.table.put_item(Item={"session_id": session_id, "ts": now, "role": role,
                                  "content": content, "ttl": now // 1000 + TTL_SECONDS})

    def history(self, session_id: str, limit: int = 10) -> list[dict]:
        from boto3.dynamodb.conditions import Key
        resp = self.table.query(KeyConditionExpression=Key("session_id").eq(session_id),
                                ScanIndexForward=False, Limit=limit)
        return list(reversed([{"role": i["role"], "content": i["content"], "ts": int(i["ts"])}
                              for i in resp["Items"]]))


def get_session_store():
    if settings.dynamodb_endpoint or settings.llm_provider == "bedrock":
        try:
            store = DynamoSessionStore()
            store.create_table_if_missing()
            return store
        except Exception:  # noqa: BLE001 - degrade gracefully for local demos
            pass
    return InMemorySessionStore()
