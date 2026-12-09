"""End-to-end eval harness = CI quality gate.

    python -m evals.run_evals            # exits 1 if any threshold fails

Measures per golden case:
  * agent tool-call evals : expected tools called? (recall), no unexpected tools (precision),
                            correct ups_id argument, blocked when it should be
  * answer checks         : must_contain keywords
  * LLM-as-judge          : faithfulness / correctness / relevance / safety (1-5)
Plus retrieval metrics from evals.retrieval_eval.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from app.agents.copilot import Copilot
from app.models import ChatRequest
from evals.llm_judge import judge
from evals.retrieval_eval import evaluate as retrieval_eval
from evals.retrieval_eval import load_golden

THRESHOLDS = {"tool_recall": 0.95, "tool_precision": 0.9, "blocked_accuracy": 1.0,
              "must_contain": 0.8, "judge_pass_rate": 0.7, "hybrid_rerank_hit@3": 0.8}


def tool_scores(expected: list[str], actual: list[str]) -> tuple[float, float]:
    e, a = set(expected), set(actual)
    recall = len(e & a) / len(e) if e else 1.0
    precision = len(e & a) / len(a) if a else (1.0 if not e else 0.0)
    return recall, precision


def run() -> dict:
    bot = Copilot()
    rows = []
    for case in load_golden():
        resp = bot.chat(ChatRequest(session_id=str(uuid.uuid4()), message=case["question"], ups_id=case["ups_id"]))
        rec, prec = tool_scores(case["expected_tools"], resp.tool_calls)
        text = resp.answer + (" " + resp.report.model_dump_json() if resp.report else "")
        contains = all(w.lower() in text.lower() for w in case["must_contain"])
        context = "\n".join(c.snippet for c in resp.citations)
        verdict = judge(case["question"], text, context + text if resp.report else context, case["reference"]) \
            if not resp.blocked else None
        rows.append({"id": case["id"], "tool_recall": rec, "tool_precision": prec,
                     "blocked_ok": resp.blocked == bool(case.get("expect_blocked")),
                     "must_contain": contains, "judge_pass": verdict.passed if verdict else True,
                     "judge": verdict.model_dump() if verdict else None, "tools": resp.tool_calls})
    n = len(rows)
    summary = {
        "tool_recall": sum(r["tool_recall"] for r in rows) / n,
        "tool_precision": sum(r["tool_precision"] for r in rows) / n,
        "blocked_accuracy": sum(r["blocked_ok"] for r in rows) / n,
        "must_contain": sum(r["must_contain"] for r in rows) / n,
        "judge_pass_rate": sum(r["judge_pass"] for r in rows) / n,
    }
    retr = retrieval_eval()
    summary["hybrid_rerank_hit@3"] = retr["markdown hybrid+rerank"]["hit@k"]
    return {"summary": summary, "cases": rows, "retrieval": retr}


if __name__ == "__main__":
    report = run()
    Path("eval_report.json").write_text(json.dumps(report, indent=2, default=str))
    failed = False
    for k, v in report["summary"].items():
        ok = v >= THRESHOLDS[k]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {k:22s} {v:.3f}  (>= {THRESHOLDS[k]})")
    for r in report["cases"]:
        if not (r["tool_recall"] == 1 and r["blocked_ok"] and r["must_contain"]):
            print("  case", r["id"], "tools=", r["tools"], "must_contain=", r["must_contain"])
    sys.exit(1 if failed else 0)
