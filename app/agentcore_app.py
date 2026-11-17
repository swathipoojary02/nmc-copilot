"""Deploy the Strands agent team to Amazon Bedrock AgentCore Runtime.

AgentCore Runtime = serverless, session-isolated (microVM per session) hosting for
agents of any framework. The contract is simple: an HTTP server exposing
POST /invocations and GET /ping on port 8080 - BedrockAgentCoreApp provides it.

    pip install bedrock-agentcore bedrock-agentcore-starter-toolkit
    agentcore configure -e app/agentcore_app.py
    agentcore launch              # builds ARM64 container -> ECR -> Runtime
    agentcore invoke '{"prompt": "Why did UPS-ATL-01 switch to battery?", "ups_id": "UPS-ATL-01"}'

Other AgentCore pieces worth naming in interviews: Memory (short/long-term),
Gateway (turns APIs/Lambdas into MCP tools), Identity (OAuth to 3rd-party tools),
Code Interpreter, Browser, Observability (OTel traces in CloudWatch).
"""
from bedrock_agentcore.runtime import BedrockAgentCoreApp

from app.agents.strands_agents import UPSAgentTeam

app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload: dict) -> dict:
    prompt = payload.get("prompt", "")
    ups_id = payload.get("ups_id")
    with UPSAgentTeam(use_field_service=False) as team:
        if ups_id and "why" in prompt.lower():
            return {"report": team.root_cause(ups_id, prompt).model_dump(mode="json")}
        return {"answer": team.ask(prompt)}


if __name__ == "__main__":
    app.run()
