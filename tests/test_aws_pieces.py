"""Offline tests for the AWS-facing code: schemas, Gateway Lambda, KB documents, memory config.
No AWS credentials, no boto3 needed."""
import inspect
import json
from types import SimpleNamespace

import pytest

from app import tools
from app.agentcore_memory import NAMESPACES
from app.gateway_lambda import ALLOWED, lambda_handler, tool_name_from_context
from app.rag.retriever import BedrockKBRetriever
from app.tool_schemas import tool_spec, tool_specs
from infra import create_agentcore_memory as mem
from infra import create_knowledge_base as kb
from infra import setup_gateway as gw


# ---------------- tool schemas (single source of truth for Gateway)
def test_schemas_match_function_signatures():
    for fn in tools.TOOLS:
        spec = tool_spec(fn)
        params = inspect.signature(fn).parameters
        assert set(spec["inputSchema"]["properties"]) == set(params)
        required = {n for n, p in params.items() if p.default is inspect.Parameter.empty}
        assert set(spec["inputSchema"]["required"]) == required
        assert spec["inputSchema"]["type"] == "object" and spec["description"]


def test_schema_types():
    props = tool_spec(tools.list_alarms)["inputSchema"]["properties"]
    assert props["ups_id"]["type"] == "string" and props["active_only"]["type"] == "boolean"
    assert tool_spec(tools.modbus_read)["inputSchema"]["properties"]["count"]["type"] == "integer"


# ---------------- Gateway Lambda
def ctx(tool: str):
    return SimpleNamespace(client_context=SimpleNamespace(custom={"bedrockAgentCoreToolName": tool}))


def test_gateway_prefix_is_stripped():
    assert tool_name_from_context(ctx("nmc-tools___get_ups_status")) == "get_ups_status"


def test_gateway_lambda_runs_a_tool():
    out = lambda_handler({"ups_id": "UPS-ATL-01"}, ctx("nmc-tools___explain_transfer"))
    body = json.loads(out["body"])
    assert out["statusCode"] == 200 and body["transfers"][0]["to"] == "battery"


def test_gateway_lambda_rejects_unknown_tool_and_bad_args():
    assert lambda_handler({}, ctx("nmc-tools___rm_rf"))["statusCode"] == 400
    assert lambda_handler({"ups_id": "NOPE"}, ctx("nmc-tools___get_ups_status"))["statusCode"] == 400
    assert lambda_handler({"bogus": 1}, ctx("nmc-tools___list_ups"))["statusCode"] == 400
    out = lambda_handler({"sql": "DROP TABLE alarms"}, ctx("nmc-tools___query_telemetry_sql"))
    assert out["statusCode"] == 400 and "SELECT" in json.loads(out["body"])["error"]


def test_gateway_allow_list_is_exactly_the_declared_tools():
    assert set(ALLOWED) == {t["name"] for t in tool_specs(tools.TOOLS)}
    target = gw.lambda_target_configuration("arn:aws:lambda:us-east-1:123456789012:function:x")
    assert len(target["mcp"]["lambda"]["toolSchema"]["inlinePayload"]) == len(tools.TOOLS)


# ---------------- Knowledge Base documents and configuration
def test_kb_documents_have_metadata_sidecars():
    docs = kb.prepare_documents("docs/corpus")
    assert "manuals/alarms_troubleshooting.md" in docs
    assert not docs["manuals/alarms_troubleshooting.md"].startswith(b"---")  # front matter moved out of the body
    meta = json.loads(docs["manuals/alarms_troubleshooting.md.metadata.json"])["metadataAttributes"]
    assert meta["doc_type"] == "troubleshooting" and "Galaxy VS" in meta["product_line"]
    assert len(docs) == 6  # 3 manuals + 3 sidecars


def test_kb_role_and_config_documents():
    n = kb.resource_names("123456789012", "us-east-1")
    trust, policy = kb.role_documents("123456789012", "us-east-1", n, "arn:aws:s3vectors:us-east-1:1:bucket/b/index/i")
    assert trust["Statement"][0]["Condition"]["StringEquals"]["aws:SourceAccount"] == "123456789012"
    actions = {a for st in policy["Statement"] for a in ([st["Action"]] if isinstance(st["Action"], str) else st["Action"])}
    assert {"bedrock:InvokeModel", "s3:GetObject", "s3vectors:QueryVectors"} <= actions
    cfg = kb.kb_configuration("us-east-1")["vectorKnowledgeBaseConfiguration"]
    assert cfg["embeddingModelConfiguration"]["bedrockEmbeddingModelConfiguration"]["dimensions"] == kb.EMBED_DIM
    assert all(3 <= len(v) <= 63 for k, v in n.items() if k.endswith("bucket"))


class FakeAgentRuntime:
    def __init__(self):
        self.kwargs = None

    def retrieve(self, **kwargs):
        self.kwargs = kwargs
        return {"retrievalResults": [{"content": {"text": "hello"}, "score": 0.9,
                                      "location": {"s3Location": {"uri": "s3://b/manuals/x.md"}}}]}


def test_kb_retriever_uses_list_contains_for_product_line():
    r = BedrockKBRetriever.__new__(BedrockKBRetriever)
    r.client, r.kb_id = FakeAgentRuntime(), "KB123"
    r.retrieve("why on battery", k=3, flt={"product_line": "Galaxy VS", "doc_type": "troubleshooting"})
    cond = r.client.kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]["filter"]["andAll"]
    assert {"listContains": {"key": "product_line", "value": "Galaxy VS"}} in cond
    assert {"equals": {"key": "doc_type", "value": "troubleshooting"}} in cond


# ---------------- AgentCore Memory strategies
def test_memory_strategies_use_known_namespaces():
    strategies = mem.strategies()
    assert {next(iter(s)) for s in strategies} == {
        "summaryMemoryStrategy", "userPreferenceMemoryStrategy", "semanticMemoryStrategy"}
    used = {ns for s in strategies for body in s.values() for ns in body["namespaceTemplates"]}
    assert used == set(NAMESPACES.values())
    assert all("{actorId}" in ns for ns in NAMESPACES.values())


@pytest.mark.parametrize("fn", tools.TOOLS)
def test_every_tool_has_a_docstring(fn):
    assert inspect.getdoc(fn)
