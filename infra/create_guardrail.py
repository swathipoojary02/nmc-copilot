"""Create the Bedrock Guardrail used by the Converse calls (run once per account).

    python infra/create_guardrail.py  -> prints BEDROCK_GUARDRAIL_ID
"""
import boto3

client = boto3.client("bedrock")

resp = client.create_guardrail(
    name="ups-copilot-guardrail",
    description="Keeps the UPS copilot on-topic, safe and grounded",
    topicPolicyConfig={"topicsConfig": [
        {"name": "UPSControlActions", "type": "DENY",
         "definition": "Requests to shut down, power off, transfer to bypass or reflash firmware of a UPS.",
         "examples": ["shut down UPS-ATL-01", "put the UPS on bypass now"]},
        {"name": "FinancialAdvice", "type": "DENY", "definition": "Investment or stock advice.", "examples": []},
    ]},
    contentPolicyConfig={"filtersConfig": [
        {"type": t, "inputStrength": "HIGH", "outputStrength": "HIGH"}
        for t in ("HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT")
    ] + [{"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"}]},
    sensitiveInformationPolicyConfig={"piiEntitiesConfig": [
        {"type": "EMAIL", "action": "ANONYMIZE"}, {"type": "IP_ADDRESS", "action": "ANONYMIZE"},
        {"type": "PASSWORD", "action": "BLOCK"}]},
    contextualGroundingPolicyConfig={"filtersConfig": [
        {"type": "GROUNDING", "threshold": 0.75}, {"type": "RELEVANCE", "threshold": 0.5}]},
    blockedInputMessaging="I can't help with that. Control actions need an operator.",
    blockedOutputsMessaging="I can't provide that answer.",
)
print("BEDROCK_GUARDRAIL_ID=", resp["guardrailId"], " version=", resp["version"])
