"""CrewAI version: role-based crew (analyst -> doc expert -> reliability engineer),
sequential process, final task returns a Pydantic RootCauseReport.
pip install crewai   (uses LiteLLM model strings, e.g. bedrock/<model-id>)
"""
from __future__ import annotations

import json

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

from app import tools as t
from app.config import settings
from app.models import RootCauseReport

LLM = f"bedrock/{settings.bedrock_model_id}"


@tool("explain_transfer")
def explain_transfer(ups_id: str) -> str:
    """Evidence for why a UPS transferred to battery or bypass."""
    return json.dumps(t.explain_transfer(ups_id), default=str)


@tool("list_alarms")
def list_alarms(ups_id: str) -> str:
    """Alarm log for a UPS, newest first."""
    return json.dumps(t.list_alarms(ups_id), default=str)


@tool("search_manuals")
def search_manuals(query: str) -> str:
    """Hybrid search over UPS manuals; returns chunks with ids."""
    return json.dumps(t.search_manuals(query))


analyst = Agent(role="Power telemetry analyst", goal="Establish exactly what happened, with timestamps",
                backstory="10 years monitoring 3-phase UPS fleets via SNMP/Modbus.",
                tools=[explain_transfer, list_alarms], llm=LLM, allow_delegation=False)
doc_expert = Agent(role="UPS documentation expert", goal="Find the manual guidance that explains the event",
                   backstory="Knows every troubleshooting guide.", tools=[search_manuals], llm=LLM)
engineer = Agent(role="Reliability engineer", goal="Conclude the root cause and actions",
                 backstory="Writes concise RCAs for data-centre operators.", llm=LLM)

facts = Task(description="Collect transfer events and alarms for {ups_id}.",
             expected_output="Timeline of events with values", agent=analyst)
guidance = Task(description="Find manual sections relevant to the events found.",
                expected_output="Relevant passages with chunk ids", agent=doc_expert, context=[facts])
rca = Task(description="Answer: {question}. Use only the timeline and passages.",
           expected_output="RootCauseReport", agent=engineer, context=[facts, guidance],
           output_pydantic=RootCauseReport)

crew = Crew(agents=[analyst, doc_expert, engineer], tasks=[facts, guidance, rca], process=Process.sequential)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"ups_id": "UPS-ATL-01", "question": "Why did UPS-ATL-01 switch to battery?"})
    print(result.pydantic.model_dump_json(indent=2))
