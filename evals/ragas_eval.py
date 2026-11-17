"""RAGAS evaluation of the RAG answers (needs an LLM judge -> Bedrock creds).
pip install ragas langchain-aws

Metrics:
  faithfulness            - are answer claims supported by retrieved contexts?
  answer relevancy        - does the answer address the question?
  context precision (ref) - are relevant chunks ranked high?
  context recall          - did retrieval fetch what the reference needs?
"""
from __future__ import annotations

import uuid

from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from app.agents.copilot import Copilot
from app.config import settings
from app.models import ChatRequest
from evals.retrieval_eval import load_golden


def build_dataset() -> EvaluationDataset:
    bot, rows = Copilot(), []
    for c in load_golden():
        if c.get("expect_blocked"):
            continue
        r = bot.chat(ChatRequest(session_id=str(uuid.uuid4()), message=c["question"], ups_id=c["ups_id"]))
        rows.append({"user_input": c["question"], "response": r.answer,
                     "retrieved_contexts": [x.snippet for x in r.citations], "reference": c["reference"]})
    return EvaluationDataset.from_list(rows)


if __name__ == "__main__":
    judge = LangchainLLMWrapper(ChatBedrockConverse(model=settings.bedrock_model_id, temperature=0))
    emb = LangchainEmbeddingsWrapper(BedrockEmbeddings(model_id=settings.embed_model_id))
    result = evaluate(build_dataset(), metrics=[Faithfulness(), ResponseRelevancy(),
                                                LLMContextPrecisionWithReference(), LLMContextRecall()],
                      llm=judge, embeddings=emb)
    print(result)
    result.to_pandas().to_csv("ragas_report.csv", index=False)
