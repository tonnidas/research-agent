"""Neo4j access: schema, chunk storage, and vector search."""

from __future__ import annotations

import os
from dataclasses import dataclass

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from .config import Config

VECTOR_INDEX = "chunk_embedding"


class StoreError(Exception):
    pass


@dataclass(frozen=True)
class EmbeddingMeta:
    model: str
    dimension: int


@dataclass
class ChunkHit:
    id: str
    text: str
    paper_id: str
    paper_title: str
    section_title: str
    section_kind: str
    page_start: int
    page_end: int
    score: float


class GraphStore:
    def __init__(self, driver: Driver, database: str):
        self._driver = driver
        self._db = database

    @classmethod
    def connect(cls, config: Config) -> GraphStore:
        s = config.neo4j
        password = os.environ.get(s.password_env)
        if not password:
            raise StoreError(f"{s.password_env} is not set; run doctor")
        driver = GraphDatabase.driver(
            s.uri,
            auth=(s.user, password),
            connection_timeout=5,
            # Schema-discovery warnings (unknown label on first run) are noise here.
            notifications_min_severity="OFF",
        )
        try:
            driver.verify_connectivity()
        except (ServiceUnavailable, AuthError) as e:
            driver.close()
            raise StoreError(f"cannot connect to Neo4j at {s.uri}: {e}; run doctor") from e
        return cls(driver, s.database)

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run(self, query: str, **params):
        records, _, _ = self._driver.execute_query(query, params, database_=self._db)
        return records

    # Schema -------------------------------------------------------------

    def embedding_meta(self) -> EmbeddingMeta | None:
        records = self._run(
            "MATCH (m:EmbeddingConfig {index: $index}) RETURN m.model AS model, m.dimension AS dim",
            index=VECTOR_INDEX,
        )
        if not records:
            return None
        return EmbeddingMeta(records[0]["model"], records[0]["dim"])

    def ensure_schema(self, meta: EmbeddingMeta) -> None:
        self._run("CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE")
        self._run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
        # Index options do not accept parameters; the dimension is a validated int.
        dim = int(meta.dimension)
        self._run(
            f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        self._run(
            "MERGE (m:EmbeddingConfig {index: $index}) SET m.model = $model, m.dimension = $dim",
            index=VECTOR_INDEX,
            model=meta.model,
            dim=dim,
        )

    def drop_embeddings(self) -> None:
        """Remove all chunks and the vector index, for a switch of embedding model."""
        self._run(f"DROP INDEX {VECTOR_INDEX} IF EXISTS")
        self._run("MATCH (c:Chunk) CALL (c) { DETACH DELETE c } IN TRANSACTIONS")
        self._run("MATCH (m:EmbeddingConfig {index: $index}) DELETE m", index=VECTOR_INDEX)

    def await_index(self, timeout_s: int = 300) -> None:
        self._run(f"CALL db.awaitIndex('{VECTOR_INDEX}', $t)", t=timeout_s)

    # Chunks -------------------------------------------------------------

    def paper_chunk_count(self, paper_id: str) -> int:
        records = self._run(
            "MATCH (:Paper {id: $pid})<-[:PART_OF]-(c:Chunk) WHERE c.embedding IS NOT NULL "
            "RETURN count(c) AS n",
            pid=paper_id,
        )
        return records[0]["n"]

    def replace_paper_chunks(
        self, paper: dict, chunks: list[dict], vectors: list[list[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        rows = [{**c, "embedding": v} for c, v in zip(chunks, vectors, strict=True)]
        # NEXT links consecutive chunks within a section.
        pairs = [
            [a["id"], b["id"]]
            for a, b in zip(chunks, chunks[1:], strict=False)
            if a["section_index"] == b["section_index"]
        ]

        def work(tx):
            tx.run(
                "MATCH (:Paper {id: $pid})<-[:PART_OF]-(c:Chunk) DETACH DELETE c",
                pid=paper["id"],
            )
            tx.run(
                "MERGE (p:Paper {id: $pid}) SET p.title = $title, p.file = $file, "
                "p.num_pages = $pages",
                pid=paper["id"],
                title=paper["title"],
                file=paper["file"],
                pages=paper["num_pages"],
            )
            tx.run(
                "MATCH (p:Paper {id: $pid}) UNWIND $rows AS r "
                "CREATE (c:Chunk) SET c = r CREATE (c)-[:PART_OF]->(p)",
                pid=paper["id"],
                rows=rows,
            )
            tx.run(
                "UNWIND $pairs AS pr MATCH (a:Chunk {id: pr[0]}), (b:Chunk {id: pr[1]}) "
                "CREATE (a)-[:NEXT]->(b)",
                pairs=pairs,
            )

        with self._driver.session(database=self._db) as session:
            session.execute_write(work)

    def vector_search(self, vector: list[float], k: int) -> list[ChunkHit]:
        records = self._run(
            f"CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $k, $vec) YIELD node, score "
            "MATCH (node)-[:PART_OF]->(p:Paper) "
            "RETURN node.id AS id, node.text AS text, p.id AS paper_id, p.title AS paper_title, "
            "node.section_title AS section_title, node.section_kind AS section_kind, "
            "node.page_start AS page_start, node.page_end AS page_end, score "
            "ORDER BY score DESC",
            k=k,
            vec=vector,
        )
        return [ChunkHit(**dict(r)) for r in records]
