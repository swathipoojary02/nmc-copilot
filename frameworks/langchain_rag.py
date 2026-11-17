"""LangChain version: LCEL RAG chain over OUR hybrid retriever, plus loading the
MCP server's tools into LangChain via langchain-mcp-adapters.
pip install langchain-core langchain-aws langchain-mcp-adapters
"""
from __future__ import annotations

import asyncio
import sys

from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough

from app.config import settings
from app.rag.retriever import HybridRetriever


class UPSHybridRetriever(BaseRetriever):
    """Adapter: exposes BM25+vector+RRF+rerank as a LangChain retriever."""
    k: int = 4
    product_line: str | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        r = HybridRetriever.from_corpus()
        flt = {"product_line": self.product_line} if self.product_line else None
        return [Document(page_content=h.chunk.text, metadata={**h.chunk.metadata, "chunk_id": h.chunk.chunk_id,
                                                              "source": h.chunk.source, "score": h.score})
                for h in r.retrieve(query, k=self.k, flt=flt)]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['chunk_id']}] {d.page_content}" for d in docs)


prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. Cite chunk ids in [brackets]. If unknown, say so."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
llm = ChatBedrockConverse(model=settings.bedrock_model_id, region_name=settings.aws_region, temperature=0)

rag_chain = (
    {"context": UPSHybridRetriever() | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)


async def mcp_tools_demo() -> None:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({"ups": {"command": sys.executable, "args": ["-m", "mcp_server.server"],
                                           "transport": "stdio"}})
    tools = await client.get_tools()
    print("MCP tools as LangChain tools:", [t.name for t in tools])
    print(await next(t for t in tools if t.name == "get_ups_status").ainvoke({"ups_id": "UPS-ATL-01"}))


if __name__ == "__main__":
    print(rag_chain.invoke("Which SNMP OID shows the UPS output source?"))
    asyncio.run(mcp_tools_demo())
