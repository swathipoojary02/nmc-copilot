"""Create an AgentCore Gateway that exposes the NMC tools as MCP tools (Lambda target).

    python -m infra.package_lambda                 # 1. build dist/nmc_tools_lambda.zip
    python -m infra.setup_gateway create           # 2. Lambda + Gateway + Cognito OAuth + target
    python -m infra.setup_gateway destroy          # tear down (see note on the Cognito pool)

Result: an HTTPS MCP endpoint (GATEWAY_URL) protected by OAuth (Cognito client-credentials).
Any MCP client can list/call the 9 tools there. `app/agents/gateway.py` connects Strands to it.

Writes .gateway_state.json (contains the OAuth client secret: it is git-ignored, keep it private).
Needs AWS credentials with IAM, Lambda, Cognito and bedrock-agentcore permissions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app import tools
from app.config import settings
from app.tool_schemas import tool_specs

STATE_FILE = Path(".gateway_state.json")
LAMBDA_NAME = "nmc-copilot-tools"
LAMBDA_ROLE = "NmcCopilotToolsLambdaRole"
TARGET_NAME = "nmc-tools"
GATEWAY_NAME = "nmc-copilot-gateway"


def lambda_target_configuration(lambda_arn: str) -> dict:
    return {"mcp": {"lambda": {"lambdaArn": lambda_arn, "toolSchema": {"inlinePayload": tool_specs(tools.TOOLS)}}}}


def create(region: str) -> dict:
    import boto3
    from bedrock_agentcore_starter_toolkit.operations.gateway.client import GatewayClient

    iam, lam = boto3.client("iam"), boto3.client("lambda", region_name=region)
    zip_path = Path("dist/nmc_tools_lambda.zip")
    if not zip_path.exists():
        raise SystemExit("Run `python -m infra.package_lambda` first.")

    print("1/4 Lambda (the tools)")
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
             "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        role_arn = iam.create_role(RoleName=LAMBDA_ROLE, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        iam.attach_role_policy(RoleName=LAMBDA_ROLE, PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
        time.sleep(10)
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=LAMBDA_ROLE)["Role"]["Arn"]
    lambda_arn = lam.create_function(
        FunctionName=LAMBDA_NAME, Runtime="python3.12", Role=role_arn, Handler="app.gateway_lambda.lambda_handler",
        Code={"ZipFile": zip_path.read_bytes()}, Timeout=30, MemorySize=512,
        Environment={"Variables": {"LLM_PROVIDER": "mock"}})["FunctionArn"]
    lam.get_waiter("function_active_v2").wait(FunctionName=LAMBDA_NAME)

    print("2/4 Gateway + Cognito OAuth authorizer")
    gc = GatewayClient(region_name=region)
    cognito = gc.create_oauth_authorizer_with_cognito(GATEWAY_NAME)
    gateway = gc.create_mcp_gateway(name=GATEWAY_NAME, authorizer_config=cognito["authorizer_config"])

    print("3/4 let the gateway invoke the Lambda")
    gateway_role = gateway["roleArn"].split("/")[-1]
    iam.put_role_policy(RoleName=gateway_role, PolicyName="invoke-tools", PolicyDocument=json.dumps({
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Action": "lambda:InvokeFunction", "Resource": lambda_arn}]}))
    time.sleep(10)

    print("4/4 target with the tool schemas")
    ctl = boto3.client("bedrock-agentcore-control", region_name=region)
    ctl.create_gateway_target(
        gatewayIdentifier=gateway["gatewayId"], name=TARGET_NAME,
        description="NMC / UPS telemetry, alarms, SNMP, Modbus and manual search tools",
        targetConfiguration=lambda_target_configuration(lambda_arn),
        credentialProviderConfigurations=[{"credentialProviderType": "GATEWAY_IAM_ROLE"}])

    state = {"region": region, "gateway_id": gateway["gatewayId"], "gateway_url": gateway["gatewayUrl"],
             "gateway_role": gateway_role, "lambda_name": LAMBDA_NAME, "lambda_role": LAMBDA_ROLE,
             "client_info": cognito["client_info"]}
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))
    print(f"\nDone.\n  export GATEWAY_URL={state['gateway_url']}\n"
          "  then: python -m app.agents.gateway   (fetches a token and lists the tools)")
    return state


def destroy() -> None:
    import boto3
    from botocore.exceptions import ClientError

    state = json.loads(STATE_FILE.read_text())
    ctl = boto3.client("bedrock-agentcore-control", region_name=state["region"])
    lam, iam = boto3.client("lambda", region_name=state["region"]), boto3.client("iam")

    def attempt(label: str, fn) -> None:
        try:
            fn()
            print("deleted", label)
        except ClientError as e:
            print(f"skip {label}: {e.response['Error']['Code']}")

    for t in ctl.list_gateway_targets(gatewayIdentifier=state["gateway_id"]).get("items", []):
        attempt(f"target {t['name']}", lambda t=t: ctl.delete_gateway_target(
            gatewayIdentifier=state["gateway_id"], targetId=t["targetId"]))
    time.sleep(5)
    attempt("gateway", lambda: ctl.delete_gateway(gatewayIdentifier=state["gateway_id"]))
    attempt("lambda", lambda: lam.delete_function(FunctionName=state["lambda_name"]))
    attempt("lambda role policy", lambda: iam.detach_role_policy(
        RoleName=state["lambda_role"], PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"))
    attempt("lambda role", lambda: iam.delete_role(RoleName=state["lambda_role"]))
    STATE_FILE.unlink(missing_ok=True)
    print("Note: the Cognito user pool created for OAuth is not deleted here; remove it in the Cognito console.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["create", "destroy"])
    ap.add_argument("--region", default=settings.aws_region)
    a = ap.parse_args()
    create(a.region) if a.action == "create" else destroy()
