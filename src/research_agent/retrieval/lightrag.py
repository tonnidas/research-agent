"""lightrag strategy: the LightRAG baseline (HKUDS, lightrag-hku) for eval.

LightRAG builds its own entity graph and vector stores in data/lightrag/ from the same
passages as our ingest step. Each of our chunks goes in as one LightRAG document whose
file_path is our chunk ID; chunks are under LightRAG's 1,200-token chunk size, so it
keeps each one whole, and its retrieved chunks map back to ours. Its LLM calls use the
extractor model and its embeddings our embedder, so it runs on any configured provider.
The answer step is the shared one (answer.ask): only retrieval differs.
"""

from __future__ import annotations

import asyncio
import json
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..db import ChunkHit, GraphStore
from ..models import Embedder
from ..workspace import Workspace

# LightRAG's default retrieval mode: its knowledge graph plus vector search over chunks.
QUERY_MODE = "mix"
# Concurrent LLM calls while indexing; LightRAG's default is 4.
MAX_ASYNC = 8


def index_dir(ws: Workspace):
    return ws.data_dir / "lightrag"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


class LightRAGIndex:
    """One LightRAG instance over data/lightrag/, behind plain function calls."""

    def __init__(self, ws: Workspace, llm: BaseChatModel, emb: Embedder):
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        self.ws, self.llm, self.emb = ws, llm, emb
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self._loop = asyncio.new_event_loop()
        index_dir(ws).mkdir(parents=True, exist_ok=True)

        # Plain functions, not bound methods: LightRAG deep-copies its settings, and a
        # bound method would copy this object with its event loop and model client.
        async def complete(prompt, system_prompt=None, history_messages=None, **_):
            return await self._complete(prompt, system_prompt, history_messages)

        async def embed(texts, context="document"):
            return await self._embed(texts, context)

        self.rag = LightRAG(
            working_dir=str(index_dir(ws)),
            llm_model_func=complete,
            llm_model_max_async=MAX_ASYNC,
            embedding_func=EmbeddingFunc(
                embedding_dim=emb.dimension(),
                func=embed,
                max_token_size=8192,
                model_name=emb.id,
                supports_asymmetric=True,
            ),
        )
        self._run(self.rag.initialize_storages())

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    async def _complete(self, prompt, system_prompt, history_messages):
        """LightRAG's LLM call. Its other options (caching, streaming) are not needed."""
        messages = [SystemMessage(system_prompt)] if system_prompt else []
        for m in history_messages or []:
            cls = HumanMessage if m["role"] == "user" else AIMessage
            messages.append(cls(m["content"]))
        messages.append(HumanMessage(prompt))
        reply = await self.llm.ainvoke(messages)
        meta = reply.usage_metadata or {}
        self.usage["calls"] += 1
        self.usage["input_tokens"] += meta.get("input_tokens", 0)
        self.usage["output_tokens"] += meta.get("output_tokens", 0)
        return _text(reply.content)

    async def _embed(self, texts: list[str], context: str = "document"):
        import numpy as np

        if context == "query":  # nomic-embed-text needs its query prefix
            vectors = [await asyncio.to_thread(self.emb.embed_query, t) for t in texts]
        else:
            vectors = await asyncio.to_thread(self.emb.embed_documents, texts)
        return np.array(vectors)

    def chunks(self) -> list[dict]:
        """Our chunks, from the chunk caches: the passages Neo4j indexes."""
        out = []
        for path in sorted(self.ws.chunks_dir.glob("*.json")):
            out.extend(json.loads(path.read_text()))
        return out

    def build(self) -> dict:
        """Index every chunk LightRAG does not have yet. Resumable: LightRAG keeps
        each document's status, so a rerun continues where it stopped."""
        chunks = self.chunks()
        ids = [c["id"] for c in chunks]
        t0 = time.perf_counter()
        self._run(self.rag.ainsert([c["text"] for c in chunks], ids=ids, file_paths=ids))
        return {
            "chunks": len(chunks),
            "seconds": round(time.perf_counter() - t0, 1),
            **self.usage,
        }

    def is_built(self) -> bool:
        return (index_dir(self.ws) / "kv_store_doc_status.json").exists()

    def retrieve(self, store: GraphStore, question: str, top_k: int) -> tuple[list[ChunkHit], dict]:
        """The top_k passages LightRAG retrieves, as our chunks, plus a trace."""
        from lightrag import QueryParam

        before = dict(self.usage)
        param = QueryParam(mode=QUERY_MODE, chunk_top_k=top_k, enable_rerank=False)
        result = self._run(self.rag.aquery_data(question, param=param))
        data = result.get("data", {})
        ids = list(dict.fromkeys(c["file_path"] for c in data.get("chunks", [])))[:top_k]
        trace = {
            "strategy": "lightrag",
            "mode": QUERY_MODE,
            "top_k": top_k,
            "entities": len(data.get("entities", [])),
            "relationships": len(data.get("relationships", [])),
            "hits": ids,
            "keyword_llm": {k: self.usage[k] - before[k] for k in self.usage},
        }
        return store.chunks_by_ids(ids), trace

    def close(self) -> None:
        try:
            self._run(self.rag.finalize_storages())
        finally:
            self._loop.close()
