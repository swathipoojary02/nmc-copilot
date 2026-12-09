"""Create (or tear down) a Bedrock Knowledge Base for the NMC manuals.

    python -m infra.create_knowledge_base create  [--region us-east-1]
    python -m infra.create_knowledge_base destroy

Pipeline built:  S3 (manuals + metadata sidecars) -> chunk -> Titan Text Embeddings v2
                 -> S3 Vectors index (cheap, serverless vector store) -> Retrieve API

Metadata filtering: each manual gets a `<file>.metadata.json` sidecar generated from the
markdown front matter (doc_type, product_line), so `product_line` filters work in Retrieve.

COST: S3 Vectors + S3 + embeddings for 3 small docs is pennies, but run `destroy` when
you're done. Needs AWS credentials with Bedrock, S3, S3 Vectors and IAM permissions, and
Titan Text Embeddings v2 enabled in the region.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.config import settings
from app.rag.chunking import parse_frontmatter

STATE_FILE = Path(".kb_state.json")
EMBED_DIM = 1024
PREFIX = "manuals/"


# ---------------------------------------------------------------- pure helpers (unit-tested)
def prepare_documents(corpus_dir: str) -> dict[str, bytes]:
    """S3 key -> bytes. Front matter is stripped from the body and moved into a metadata sidecar."""
    out: dict[str, bytes] = {}
    for path in sorted(Path(corpus_dir).glob("*.md")):
        meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        out[f"{PREFIX}{path.name}"] = body.encode("utf-8")
        out[f"{PREFIX}{path.name}.metadata.json"] = json.dumps({"metadataAttributes": meta}).encode("utf-8")
    return out


def resource_names(account: str, region: str) -> dict[str, str]:
    return {
        "docs_bucket": f"nmc-copilot-docs-{account}-{region}",
        "vector_bucket": f"nmc-copilot-vec-{account}-{region}",
        "index": "manuals",
        "role": "NmcCopilotKbRole",
        "kb": "nmc-copilot-manuals",
    }


def role_documents(account: str, region: str, names: dict[str, str], index_arn: str) -> tuple[dict, dict]:
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "bedrock.amazonaws.com"}, "Action": "sts:AssumeRole",
        "Condition": {"StringEquals": {"aws:SourceAccount": account},
                      "ArnLike": {"aws:SourceArn": f"arn:aws:bedrock:{region}:{account}:knowledge-base/*"}}}]}
    policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "bedrock:InvokeModel",
         "Resource": f"arn:aws:bedrock:{region}::foundation-model/{settings.embed_model_id}"},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{names['docs_bucket']}"},
        {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{names['docs_bucket']}/*"},
        {"Effect": "Allow", "Action": ["s3vectors:GetIndex", "s3vectors:QueryVectors", "s3vectors:PutVectors",
                                       "s3vectors:GetVectors", "s3vectors:DeleteVectors"], "Resource": index_arn}]}
    return trust, policy


def kb_configuration(region: str) -> dict:
    return {"type": "VECTOR", "vectorKnowledgeBaseConfiguration": {
        "embeddingModelArn": f"arn:aws:bedrock:{region}::foundation-model/{settings.embed_model_id}",
        "embeddingModelConfiguration": {"bedrockEmbeddingModelConfiguration": {
            "dimensions": EMBED_DIM, "embeddingDataType": "FLOAT32"}}}}


# ---------------------------------------------------------------- AWS calls
def _wait(label: str, fetch, done: set[str], failed: set[str], every: int = 5, timeout: int = 900) -> str:
    start = time.time()
    while time.time() - start < timeout:
        status = fetch()
        print(f"  {label}: {status}")
        if status in done:
            return status
        if status in failed:
            raise RuntimeError(f"{label} ended in {status}")
        time.sleep(every)
    raise TimeoutError(label)


def create(region: str, corpus_dir: str) -> dict:
    import boto3
    from botocore.exceptions import ClientError

    account = boto3.client("sts", region_name=region).get_caller_identity()["Account"]
    n = resource_names(account, region)
    s3, s3v = boto3.client("s3", region_name=region), boto3.client("s3vectors", region_name=region)
    iam, agent = boto3.client("iam"), boto3.client("bedrock-agent", region_name=region)

    print("1/6 documents -> S3")
    try:
        s3.create_bucket(Bucket=n["docs_bucket"], **({} if region == "us-east-1" else {
            "CreateBucketConfiguration": {"LocationConstraint": region}}))
    except ClientError as e:
        if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
            raise
    for key, body in prepare_documents(corpus_dir).items():
        s3.put_object(Bucket=n["docs_bucket"], Key=key, Body=body)

    print("2/6 S3 Vectors bucket + index")
    try:
        s3v.create_vector_bucket(vectorBucketName=n["vector_bucket"])
    except ClientError as e:
        if "Conflict" not in e.response["Error"]["Code"]:
            raise
    try:
        s3v.create_index(vectorBucketName=n["vector_bucket"], indexName=n["index"], dataType="float32",
                         dimension=EMBED_DIM, distanceMetric="cosine",
                         # Bedrock stores chunk text in this key; it is too large to be filterable
                         metadataConfiguration={"nonFilterableMetadataKeys": ["AMAZON_BEDROCK_TEXT"]})
    except ClientError as e:
        if "Conflict" not in e.response["Error"]["Code"]:
            raise
    index_arn = s3v.get_index(vectorBucketName=n["vector_bucket"], indexName=n["index"])["index"]["indexArn"]

    print("3/6 IAM role for the knowledge base")
    trust, policy = role_documents(account, region, n, index_arn)
    try:
        role_arn = iam.create_role(RoleName=n["role"], AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=n["role"])["Role"]["Arn"]
    iam.put_role_policy(RoleName=n["role"], PolicyName="kb-access", PolicyDocument=json.dumps(policy))
    time.sleep(10)  # IAM is eventually consistent

    print("4/6 knowledge base")
    kb_id = None
    for attempt in range(6):
        try:
            kb_id = agent.create_knowledge_base(
                name=n["kb"], roleArn=role_arn, knowledgeBaseConfiguration=kb_configuration(region),
                storageConfiguration={"type": "S3_VECTORS", "s3VectorsConfiguration": {"indexArn": index_arn}},
            )["knowledgeBase"]["knowledgeBaseId"]
            break
        except ClientError as e:
            if e.response["Error"]["Code"] != "ValidationException" or attempt == 5:
                raise
            time.sleep(10)  # role not assumable yet
    _wait("knowledge base", lambda: agent.get_knowledge_base(knowledgeBaseId=kb_id)["knowledgeBase"]["status"],
          {"ACTIVE"}, {"FAILED"})

    print("5/6 data source")
    ds_id = agent.create_data_source(
        knowledgeBaseId=kb_id, name="manuals",
        dataSourceConfiguration={"type": "S3", "s3Configuration": {
            "bucketArn": f"arn:aws:s3:::{n['docs_bucket']}", "inclusionPrefixes": [PREFIX]}},
        vectorIngestionConfiguration={"chunkingConfiguration": {
            "chunkingStrategy": "FIXED_SIZE",
            "fixedSizeChunkingConfiguration": {"maxTokens": 300, "overlapPercentage": 20}}},
    )["dataSource"]["dataSourceId"]

    print("6/6 ingestion job")
    job = agent.start_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=ds_id)["ingestionJob"]["ingestionJobId"]
    _wait("ingestion", lambda: agent.get_ingestion_job(
        knowledgeBaseId=kb_id, dataSourceId=ds_id, ingestionJobId=job)["ingestionJob"]["status"],
          {"COMPLETE"}, {"FAILED"})

    state = {"region": region, "account": account, "names": n, "kb_id": kb_id, "ds_id": ds_id, "role_arn": role_arn}
    STATE_FILE.write_text(json.dumps(state, indent=2))
    print(f"\nDone. Export these:\n  export BEDROCK_KB_ID={kb_id}\n  export BEDROCK_KB_DS_ID={ds_id}")
    return state


def destroy() -> None:
    import boto3
    from botocore.exceptions import ClientError

    state = json.loads(STATE_FILE.read_text())
    region, n = state["region"], state["names"]
    agent = boto3.client("bedrock-agent", region_name=region)
    s3, s3v, iam = boto3.client("s3", region_name=region), boto3.client("s3vectors", region_name=region), boto3.client("iam")

    def attempt(label: str, fn) -> None:
        try:
            fn()
            print(f"deleted {label}")
        except ClientError as e:
            print(f"skip {label}: {e.response['Error']['Code']}")

    attempt("data source", lambda: agent.delete_data_source(knowledgeBaseId=state["kb_id"], dataSourceId=state["ds_id"]))
    time.sleep(10)
    attempt("knowledge base", lambda: agent.delete_knowledge_base(knowledgeBaseId=state["kb_id"]))
    attempt("vector index", lambda: s3v.delete_index(vectorBucketName=n["vector_bucket"], indexName=n["index"]))
    attempt("vector bucket", lambda: s3v.delete_vector_bucket(vectorBucketName=n["vector_bucket"]))

    def empty_and_delete_bucket() -> None:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=n["docs_bucket"]):
            for obj in page.get("Contents", []):
                s3.delete_object(Bucket=n["docs_bucket"], Key=obj["Key"])
        s3.delete_bucket(Bucket=n["docs_bucket"])

    attempt("docs bucket", empty_and_delete_bucket)
    attempt("role policy", lambda: iam.delete_role_policy(RoleName=n["role"], PolicyName="kb-access"))
    attempt("role", lambda: iam.delete_role(RoleName=n["role"]))
    STATE_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["create", "destroy"])
    ap.add_argument("--region", default=settings.aws_region)
    ap.add_argument("--corpus", default=settings.corpus_dir)
    args = ap.parse_args()
    create(args.region, args.corpus) if args.action == "create" else destroy()
