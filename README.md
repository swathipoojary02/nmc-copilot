# NMC Copilot: GenAI ops assistant for 3-phase UPS fleets

An AI copilot for data-centre operators. It monitors UPS units through their network
management card (SNMP UPS-MIB + Modbus TCP), explains events ("**why did UPS-ATL-01
switch to battery?**"), predicts battery risk, answers questions from the manuals and
drafts maintenance work orders. It is built with Amazon Bedrock, Claude, Strands Agents, MCP,
hybrid RAG, rigorous evals and a full CI/CD pipeline.

> All device data is **simulated**, and the manuals in `docs/corpus/` are **synthetic** training
> content. This is a portfolio project, not a vendor product.

## Architecture

```
                 Streamlit UI ──► FastAPI (/chat, /ups/*, /search)
                                     │
             ┌───────────────────────┴───────────────────────────┐
             │  Copilot workflow (app/agents/copilot.py)          │  ◄─ deterministic, cheap, evaluable
             │  Strands multi-agent team (strands_agents.py)      │  ◄─ open-ended questions
             │  → deployable to Bedrock AgentCore Runtime         │
             └───┬──────────────┬─────────────────┬───────────────┘
   Guardrails    │ MCP (stdio/  │ Hybrid RAG       │ Bedrock Converse / Anthropic API
  (Bedrock +     │ HTTP)        │ BM25 + vector    │ structured output = Pydantic JSON Schema
   local)        ▼              │ RRF + rerank     ▼
        Python MCP server       │ metadata filter  Claude
        (telemetry, alarms,     ▼
        SNMP, Modbus, SQL,   Qdrant / Chroma / pgvector  |  Bedrock Knowledge Bases (managed)
        manuals)             PostgreSQL (telemetry historian) | DynamoDB (chat sessions)
        TypeScript MCP server (field-service work orders)
                         ▲
        UPS + NMC simulator (5 units × scenarios: utility failure, overload, battery aging, high temp)
```

## Skill → where it lives

| Skill | Files |
|---|---|
| Python, SQL (window functions, guarded text-to-SQL) | `app/`, `app/data/telemetry_repo.py` |
| TypeScript | `mcp-ts/src/server.ts` (MCP server), `mcp-ts/src/client.ts` (MCP client) |
| Bedrock Converse API, Guardrails | `app/llm/client.py`, `infra/create_guardrail.py` |
| Bedrock Knowledge Bases | `BedrockKBRetriever` in `app/rag/retriever.py`, ingestion in Airflow DAG |
| Claude (Anthropic API) | `AnthropicLLM` in `app/llm/client.py`, `frameworks/autogen_team.py` |
| Structured outputs (JSON Schema, Pydantic) | `app/models.py`, forced tool call + validate/repair loop in `client.py` |
| Prompt engineering | system prompts in `copilot.py`, `strands_agents.py`, judge rubric in `evals/llm_judge.py` |
| Embeddings | `app/rag/embeddings.py` (Titan v2 + offline hashing embedder) |
| Chunking strategies | `app/rag/chunking.py` (fixed / recursive / markdown-section + contextual headers) |
| Hybrid search, reranking, metadata filtering | `app/rag/bm25.py`, `app/rag/retriever.py` (RRF, Bedrock Rerank) |
| Vector DBs: Chroma / Qdrant / pgvector | `app/rag/vectorstores.py` |
| PostgreSQL, DynamoDB | `app/data/telemetry_repo.py`, `app/data/session_store.py` |
| MCP servers & clients | `mcp_server/server.py` (tools, resource, prompt), `mcp-ts/`, `MCPClient` in Strands |
| Strands Agents (multi-agent) | `app/agents/strands_agents.py` (agents-as-tools over 2 MCP servers) |
| Bedrock AgentCore | `app/agentcore_app.py` |
| LangChain, LangGraph | `frameworks/langchain_rag.py`, `frameworks/langgraph_agent.py` (HITL interrupt + checkpoint) |
| CrewAI, AutoGen, Semantic Kernel, Haystack | `frameworks/crewai_crew.py`, `autogen_team.py`, `semantic_kernel_agent.py`, `haystack_pipeline.py` |
| Airflow, n8n, Zapier | `workflows/airflow/dags/`, `workflows/n8n/`, `scripts/alarm_forwarder.py` |
| Evaluation: golden set, RAGAS, DeepEval, LLM-as-judge, tool-call evals | `evals/` |
| FastAPI, Streamlit | `app/api.py`, `ui/streamlit_app.py` |
| Git, GitHub Actions, Docker, Jenkins | `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, `Jenkinsfile` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows/WSL: same inside Ubuntu
pip install -r requirements-dev.txt

make test        # 18 offline unit tests (mock LLM, SQLite, in-memory vectors)
make evals       # quality gate: tool-call evals, judge, retrieval metrics
make retrieval   # compare chunking × retrieval modes
make api         # http://localhost:8000/docs
make ui          # http://localhost:8501
make up          # full stack: Postgres+pgvector, Qdrant, DynamoDB local, API, MCP, UI

# real models
export LLM_PROVIDER=bedrock AWS_REGION=us-east-1      # needs Bedrock model access
python infra/create_guardrail.py                       # -> export BEDROCK_GUARDRAIL_ID=...
make agents                                            # Strands team over MCP
cd mcp-ts && npm install && npm run build              # TS MCP server + client
```

Use the MCP server from Claude Desktop by adding this to `claude_desktop_config.json`:
```json
{"mcpServers": {"ups": {"command": "python", "args": ["-m", "mcp_server.server"], "cwd": "/path/to/ups-copilot"}}}
```

## Retrieval results (offline, hashing embedder, 9 golden questions)

| chunking | mode | hit@3 | MRR | nDCG@3 |
|---|---|---|---|---|
| fixed | vector | 0.444 | 0.336 | 0.319 |
| fixed | hybrid+rerank | 0.778 | 0.611 | 0.603 |
| recursive | hybrid+rerank | 0.889 | 0.704 | 0.649 |
| markdown | bm25 | 0.889 | 0.852 | 0.687 |
| markdown | hybrid | 0.889 | 0.773 | 0.733 |
| **markdown** | **hybrid+rerank** | **0.889** | **0.856** | **0.756** |

Takeaway: structure-aware chunking with heading context was the biggest single win, and
reranking improved ranking quality (MRR/nDCG). Re-run with Titan embeddings for real numbers.

## Verified vs. not yet verified
**Verified offline (tests, evals, lint pass):** hybrid RAG, guardrails, tool routing, structured outputs, API/UI, eval gates, tool schemas, Gateway Lambda dispatch, KB document/metadata builders, memory strategy definitions.

**Written but not run against real AWS (needs your account):** `infra/create_knowledge_base.py`, `infra/create_agentcore_memory.py`, `infra/package_lambda.py`, `infra/setup_gateway.py`, `app/agents/gateway.py`. Expect small API-shape fixes on first run. These create billable resources: run the matching `destroy`/`--delete` when done.

**Install split:** `requirements.txt` (core), `-agents` (Strands/AgentCore/MCP), `-evals` (RAGAS/DeepEval), `-dev` (pytest/ruff/bandit). `make install-extras` installs the extras.
