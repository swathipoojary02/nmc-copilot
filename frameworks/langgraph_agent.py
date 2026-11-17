r"""LangGraph version: explicit state machine + human-in-the-loop checkpoint.

   START -> guard -> route --(root_cause)--> gather_evidence -> retrieve -> diagnose -> maybe_ticket -> END
                         \--(other)--------------------------> retrieve -> answer ---------------------> END

Why LangGraph? Deterministic control flow you can draw, durable checkpoints
(resume after a crash / human approval), interrupts before risky nodes.
pip install langgraph langchain-aws
"""
from __future__ import annotations

from typing import Literal, TypedDict

from langchain_aws import ChatBedrockConverse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app import tools
from app.agents.copilot import SYSTEM, route
from app.config import settings
from app.guardrails.policy import check_input
from app.llm.client import dumps
from app.models import RootCauseReport


class State(TypedDict, total=False):
    question: str
    ups_id: str | None
    intent: str
    blocked: bool
    evidence: dict
    context: str
    report: RootCauseReport
    answer: str
    ticket: dict


llm = ChatBedrockConverse(model=settings.bedrock_model_id, region_name=settings.aws_region, temperature=0)


def guard(s: State) -> State:
    return {"blocked": not check_input(s["question"]).allowed}


def classify(s: State) -> State:
    return {"intent": route(s["question"], has_ups=bool(s.get("ups_id")))}


def gather_evidence(s: State) -> State:
    return {"evidence": tools.explain_transfer(s["ups_id"])}


def retrieve(s: State) -> State:
    hits = tools.search_manuals(s["question"], k=3)
    return {"context": "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)}


def diagnose(s: State) -> State:
    structured = llm.with_structured_output(RootCauseReport)  # JSON-schema tool forcing under the hood
    report = structured.invoke([("system", SYSTEM), ("user", f"QUESTION: {s['question']}\nUPS: {s['ups_id']}\n"
                                                             f"TOOL RESULTS: {dumps(s['evidence'])}\nCONTEXT: {s['context']}")])
    return {"report": report, "answer": report.probable_cause}


def answer(s: State) -> State:
    msg = llm.invoke([("system", SYSTEM), ("user", f"QUESTION: {s['question']}\nCONTEXT: {s['context']}")])
    return {"answer": msg.content}


def maybe_ticket(s: State) -> State:
    # graph is compiled with interrupt_before=["maybe_ticket"]: a human approves before this runs
    if s["report"].requires_field_service:
        return {"ticket": {"ups_id": s["ups_id"], "summary": s["report"].probable_cause, "status": "draft"}}
    return {}


def after_guard(s: State) -> Literal["classify", "__end__"]:
    return END if s["blocked"] else "classify"


def after_classify(s: State) -> Literal["gather_evidence", "retrieve"]:
    return "gather_evidence" if s["intent"] == "root_cause" else "retrieve"


def after_retrieve(s: State) -> Literal["diagnose", "answer"]:
    return "diagnose" if s["intent"] == "root_cause" else "answer"


g = StateGraph(State)
for name, fn in [("guard", guard), ("classify", classify), ("gather_evidence", gather_evidence),
                 ("retrieve", retrieve), ("diagnose", diagnose), ("answer", answer), ("maybe_ticket", maybe_ticket)]:
    g.add_node(name, fn)
g.add_edge(START, "guard")
g.add_conditional_edges("guard", after_guard)
g.add_conditional_edges("classify", after_classify)
g.add_edge("gather_evidence", "retrieve")
g.add_conditional_edges("retrieve", after_retrieve)
g.add_edge("diagnose", "maybe_ticket")
g.add_edge("maybe_ticket", END)
g.add_edge("answer", END)
graph = g.compile(checkpointer=MemorySaver(), interrupt_before=["maybe_ticket"])

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "demo-1"}}
    out = graph.invoke({"question": "Why did UPS-ATL-01 switch to battery?", "ups_id": "UPS-ATL-01"}, cfg)
    print(out["report"].model_dump_json(indent=2))
    print("paused before:", graph.get_state(cfg).next)   # ('maybe_ticket',) -> human approves
    print(graph.invoke(None, cfg).get("ticket"))         # resume from checkpoint
