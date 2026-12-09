.PHONY: install install-extras test evals retrieval api ui mcp mcp-http agents up down

install:
	pip install -r requirements-dev.txt

install-extras:
	pip install -r requirements-agents.txt -r requirements-evals.txt -r frameworks/requirements-frameworks.txt
test:
	LLM_PROVIDER=mock pytest -q
evals:
	LLM_PROVIDER=mock python -m evals.run_evals
retrieval:
	python -m evals.retrieval_eval
api:
	uvicorn app.api:app --reload --port 8000
ui:
	streamlit run ui/streamlit_app.py
mcp:
	python -m mcp_server.server
mcp-http:
	python -m mcp_server.server --http
agents:
	LLM_PROVIDER=bedrock python -m app.agents.strands_agents "Why did UPS-ATL-01 switch to battery?"
up:
	docker compose up --build
down:
	docker compose down -v
