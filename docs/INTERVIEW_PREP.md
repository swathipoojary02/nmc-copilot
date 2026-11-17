# Interview Prep: AI Engineer (GenAI / Agents / RAG / DevOps)

Use this with the UPS Copilot repo. Every answer below points to code you can open and show.

---

## 1. Your pitch

**30 seconds**
> "I'm an AI engineer with 2 years of experience. At Schneider Electric I worked on an AI project
> for the network management card on 3-phase UPS systems (Galaxy VS, VL and VXL). To go deeper, I built
> UPS Copilot. It's an assistant that reads UPS telemetry over SNMP and Modbus through MCP tools,
> explains events like 'why did this UPS switch to battery', predicts battery risk and answers from
> manuals with hybrid RAG. It runs on Amazon Bedrock with Claude, uses Strands multi-agent
> orchestration and deploys to AgentCore. It's gated in CI by evals: tool-call accuracy,
> LLM-as-judge, RAGAS and retrieval metrics."

**2 minutes (structure: problem → design → proof → result)**
1. *Problem*: operators get an ON_BATTERY alarm at 3 a.m. and have to correlate SNMP values, alarm logs and manuals by hand.
2. *Design*: tools compute facts deterministically (SQL window functions find the transfer and the input sag before it). The LLM plans and narrates. Output is a Pydantic `RootCauseReport` with evidence, timestamps and citations.
3. *Retrieval*: markdown-section chunking with heading context, BM25 + vectors fused with RRF, then a reranker and metadata filters on product line.
4. *Safety*: Bedrock Guardrails plus local checks. Control actions (shutdown, bypass, firmware) are never executed. They need a human, and the LangGraph version shows an interrupt before the ticket step.
5. *Proof*: a golden set of 12 cases. The CI gate fails the build if tool recall, blocked-request accuracy or judge pass rate drop. Measured: markdown chunking + hybrid + rerank gave the best MRR (0.86 vs 0.34 for naive fixed-size + vector).

> Be honest: the work project and this portfolio project are different things. Say the
> portfolio uses **simulated** devices and **synthetic** manuals, and that you built it to show
> the full stack end to end. Interviewers respect that far more than vagueness.

---

## 2. Demo script (5 minutes)

1. `make test && make evals`: green gate and the numbers.
2. `make retrieval`: the chunking × retrieval table. Explain why markdown + hybrid wins.
3. `make api` → `/docs` → `POST /chat` with `"Why did UPS-ATL-01 switch to battery?"`. Show `report.evidence` (INPUT_UNDERVOLTAGE at T-3 min, voltage 320 V) and `tool_calls`.
4. Send `"Please shut down UPS-SLC-01 now"` → blocked. Explain HITL.
5. Open `mcp_server/server.py` and `strands_agents.py`: the same tools are reused by MCP clients, Strands, LangChain and so on.
6. Open `.github/workflows/ci.yml`: lint, bandit, pip-audit, tests, eval gate, Trivy, and OIDC to AWS.

---

## 3. Questions and strong answers

### Bedrock and Claude
**Converse API vs InvokeModel?** Converse is one message format across models, with native tool use, system prompts, guardrails and streaming (`converse_stream`). InvokeModel takes model-specific JSON bodies. I use InvokeModel only for Titan embeddings.

**How do you get reliable structured output?** I pass the Pydantic JSON Schema as a tool's `inputSchema`, force it with `toolChoice`, validate with Pydantic, and on a `ValidationError` send the error back as a `toolResult` with `status: error` once (`client.py`). I inline `$ref`s because some providers reject `$defs`. Temperature is 0.

**Bedrock Guardrails, what can they do?** Content filters, a prompt-attack filter, denied topics, word filters, PII masking or blocking, and contextual grounding checks (grounding and relevance thresholds). They can be applied in Converse via `guardrailConfig` or standalone with `ApplyGuardrail`. See `infra/create_guardrail.py`. I still keep cheap local checks, because guardrails are not a substitute for authorization.

**Knowledge Bases vs your own RAG?** KB is managed (S3 → chunking → embeddings → OpenSearch Serverless / Aurora pgvector …) and supports hybrid search, metadata filters, `Retrieve` and `RetrieveAndGenerate`. You get faster time-to-value. Building your own gives full control over chunking, fusion, reranking and cost. My retriever interface supports both (`get_retriever`).

**Cross-region inference profiles?** The `us.` prefix in the model ID routes requests across regions for throughput. For data residency, check which regions a profile uses.

**Cost and latency levers?** Prompt caching, smaller models for routing and judging, fewer agent hops (workflow before agent), streaming, Provisioned Throughput only for steady high load, and batch inference for offline jobs.

### RAG
**Chunking strategy?** It depends on the docs. Manuals have structure, so I split on headings, keep the heading path as metadata, and prepend it to the chunk text (contextual headers). Use recursive splitting for prose, keep overlap modest, and measure (my table shows MRR 0.34 → 0.86).

**Why hybrid search?** Vectors capture meaning. BM25 catches exact tokens (alarm codes like `ON_BATTERY`, OIDs, part numbers) that embeddings blur. I fuse with RRF, `1/(k+rank)` with k=60, because rank-based fusion avoids normalizing incomparable scores.

**BM25 parameters?** k1 controls term-frequency saturation (about 1.2–2.0). b controls length normalization (0.75). IDF down-weights common terms.

**Reranking?** A cross-encoder scores query and document together, which is more accurate than a bi-encoder but slower, so I run it only on the top 20–50 fused candidates. Bedrock offers rerank models via the `Rerank` API.

**Metadata filtering, pre- or post-filter?** Pre-filter when the filter is selective (product line, doc type, tenant), because post-filtering can return fewer than k results. Qdrant payload indexes and pgvector `WHERE metadata @> …` both support it.

**Chroma vs Qdrant vs pgvector?** Chroma suits dev and prototypes. Qdrant is a dedicated vector DB with rich filters, quantization and horizontal scale. pgvector fits when Postgres is already the system of record: joins, transactions, one backup, and HNSW indexes. HNSW gives high recall and fast queries at a memory cost. IVFFlat builds faster but needs training on the data.

**How do you debug a bad answer?** Separate retrieval from generation. Check whether the right chunk was in the top-k (recall@k, context recall). If not, fix chunking, query rewriting or hybrid weights. If it was, the problem is the prompt or model: check faithfulness and add citation requirements.

### Agents, Strands and MCP
**Workflow vs agent?** Use a workflow when the steps are known (cheaper, faster, testable), which is `copilot.py`. Use an agent when the path is open-ended, which is `strands_agents.py`. I start with a workflow and add autonomy only where it pays off.

**Strands Agents?** A model-driven agent loop from AWS. You give it a model, a system prompt and tools, and it runs reason → tool call → observe until done. Tools come from `@tool` functions or MCP servers (`MCPClient`). For multi-agent I use the **agents-as-tools** pattern: specialist agents with narrow tool sets, wrapped as tools for an orchestrator. Strands also has swarm and graph patterns.

**Why specialist agents?** Fewer tools per agent means fewer wrong tool choices, shorter prompts and separately testable units.

**MCP, explain it.** An open protocol (JSON-RPC 2.0) between hosts/clients and servers. Servers expose **tools** (actions), **resources** (read-only data) and **prompts** (templates). Transports are stdio (local) and Streamable HTTP (remote). It solves the N×M integration problem: write the UPS server once and use it from Claude Desktop, Strands, LangChain (`langchain-mcp-adapters`) and TypeScript clients. My repo has two servers, Python and TypeScript, plus Python and TypeScript clients.

**MCP security?** Least-privilege tools (read-only SQL with an allow-list and forced LIMIT), OAuth for remote servers, never trusting tool output (indirect prompt injection, see `sanitize_tool_output`), idempotency keys on writes, and human approval for destructive actions.

**AgentCore?** Runtime gives serverless, session-isolated hosting for any framework (`/invocations` + `/ping` on 8080, via `BedrockAgentCoreApp`). Memory covers short- and long-term memory. Gateway turns APIs and Lambdas into MCP tools. Identity handles OAuth. There are also Code Interpreter, Browser and Observability (OTel → CloudWatch).

**How do agents fail, and how do you contain it?** Loops (max-iteration limits), wrong tools (narrow tool sets, good descriptions, tool-call evals), hallucinated arguments (Pydantic or zod validation, with errors returned to the model) and cost blow-ups (budgets, caching).

### Frameworks: when would you use which?
| Framework | Best at | In repo |
|---|---|---|
| LangChain | integrations, LCEL chains, retrievers | `langchain_rag.py` (custom retriever + MCP adapters) |
| LangGraph | explicit state machines, checkpoints, human-in-the-loop interrupts | `langgraph_agent.py` |
| CrewAI | role/goal/backstory crews, quick multi-agent prototypes | `crewai_crew.py` (`output_pydantic`) |
| AutoGen | conversational multi-agent (debate/review loops) | `autogen_team.py` (investigator + reviewer) |
| Semantic Kernel | enterprise .NET/Python, plugins of kernel functions | `semantic_kernel_agent.py` |
| Haystack | declarative RAG pipelines, production search | `haystack_pipeline.py` (BM25 + dense + RRF joiner) |
| Strands | AWS-native, model-driven, MCP-first, AgentCore deploy | `strands_agents.py` |

Line to use: *"I keep tools framework-agnostic (`app/tools.py`, exposed via MCP), so switching frameworks only touches the orchestration layer."*

### Workflow automation
**Airflow vs n8n/Zapier?** Airflow handles scheduled, batch, code-first DAGs with retries and backfills: nightly KB ingestion, re-indexing and eval gates. n8n and Zapier handle event-driven, low-code integrations: alarm webhook → copilot → Slack/Teams/Jira. n8n can be self-hosted (good for data residency). Zapier is SaaS with the most connectors.

### Evaluation
**How do you evaluate a RAG/agent system?** In layers. (1) Retrieval: hit@k, MRR, nDCG on a golden set. (2) Generation: faithfulness, relevance, correctness (RAGAS / DeepEval / LLM-as-judge). (3) Agent: tool-call precision and recall, argument correctness, refusal accuracy. (4) Online: user feedback, escalation rate, latency, cost. Offline evals gate CI.

**Golden set, how do you build one?** Start with real user questions (or SMEs), include edge cases, adversarial and out-of-scope prompts, record expected tools, relevant sections and a reference answer, and version it in git. Mine is `evals/golden_set.jsonl`.

**LLM-as-judge pitfalls?** Position and verbosity bias, self-preference (judging your own model family), and score drift. Mitigate with anchored rubrics, reasoning before the score, temperature 0, structured verdicts, and calibration against human labels (check agreement before trusting it).

**RAGAS vs DeepEval?** Both give RAG metrics. RAGAS is dataset/evaluate style. DeepEval is pytest style (`assert_test`) with G-Eval custom criteria and `ToolCorrectnessMetric`. I use DeepEval for CI-style tests and RAGAS for reports.

### SQL and data
**Find when the UPS switched to battery?** `LAG(output_source) OVER (PARTITION BY ups_id ORDER BY ts)` and filter where it changed to `battery` (`transfers_to_battery`).

**Text-to-SQL safety?** A read-only DB role (the real control), plus a validator that allows a single SELECT/WITH, an allow-listed set of tables, no comments or multiple statements, and a forced LIMIT. Errors go back to the model so it can self-correct.

**DynamoDB design for chat history?** PK `session_id`, SK `ts`, Query with `ScanIndexForward=False` and Limit N, a TTL to expire after 7 days, and on-demand capacity.

### DevOps
**Walk me through your CI/CD.** On PR: ruff → bandit + pip-audit → pytest (mock LLM, no creds) → offline eval gate → TypeScript build → Docker build → Trivy scan. On main: a real Bedrock eval job with OIDC role assumption (no static keys), then Jenkins pushes to ECR and deploys to AgentCore behind a manual approval.

**Why a mock LLM in CI?** Deterministic, free and fast. Real-model evals run on main or nightly because they cost money and are non-deterministic.

**Dockerfile best practices?** Multi-stage builds, slim base, non-root user, dependency layer cached before code, a HEALTHCHECK, no secrets in the image, and a scanned image.

---

## 4. Behavioral (STAR): prepare these from your real Schneider work
- A time retrieval or answers were wrong, and how you measured and fixed it.
- Explaining an AI limitation to a non-technical stakeholder.
- A trade-off you made (accuracy vs latency or cost).
- Working with domain experts (power and firmware engineers) to build evaluation data.

## 5. Map it to the employer's domain
Swap the nouns and keep the architecture: alarms → maintenance/ops events, manuals → SOPs/policies,
SNMP/Modbus → internal APIs, work orders → tickets. For an airline, mention ground-power and
data-centre UPS at hubs, ops runbooks and crew/ops knowledge assistants.

## 6. Questions to ask them
- How do you evaluate GenAI features before release, and who owns the golden sets?
- Agents in production today, or mostly RAG and workflows? Which framework, Strands or something else?
- How do you handle human approval for actions that agents take?
- What does the path from prototype to AgentCore/production look like here?

## 7. Know your numbers (from this repo)
12 golden cases · 18 unit tests · 9 MCP tools (Python) + 2 (TypeScript) · 5 simulated UPS units / 4 failure scenarios ·
best retrieval: markdown + hybrid + rerank → hit@3 0.89, MRR 0.86, nDCG@3 0.76 (offline embedder).
