"""Neo4j access: schema, chunk storage, and vector search."""

from __future__ import annotations

import os
from dataclasses import dataclass

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from .config import Config
from .pipeline.extract import ENTITY_TYPES, PAPER, SIGNATURES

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

    def ensure_graph_constraints(self) -> None:
        for label in ("Paper", "Researcher", "Institution", *ENTITY_TYPES):
            name = f"{label.lower()}_id"
            self._run(
                f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE"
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
                # Keep the OpenAlex title once metadata has been found.
                "MERGE (p:Paper {id: $pid}) SET p.parsed_title = $title, p.file = $file, "
                "p.num_pages = $pages, p.title = CASE WHEN p.metadata_status = 'found' "
                "THEN p.title ELSE $title END "
                # New chunk nodes have no MENTIONED_IN edges, so extraction must rewrite.
                "REMOVE p.extract_fp",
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

    # Metadata -----------------------------------------------------------

    def paper_metadata_status(self, paper_id: str) -> str | None:
        records = self._run(
            "MATCH (p:Paper {id: $pid}) RETURN p.metadata_status AS status", pid=paper_id
        )
        return records[0]["status"] if records else None

    def write_metadata(self, paper_id: str, meta: dict | None) -> None:
        """Replace a paper's metadata. meta is PaperMetadata.to_dict(), or None if not found."""

        def work(tx):
            tx.run("MATCH (p:Paper {id: $pid})<-[r:AUTHORED]-() DELETE r", pid=paper_id)
            tx.run(
                "MATCH ()-[aw:AFFILIATED_WITH]->() WHERE $pid IN aw.papers "
                "SET aw.papers = [x IN aw.papers WHERE x <> $pid] "
                "WITH aw WHERE size(aw.papers) = 0 DELETE aw",
                pid=paper_id,
            )
            if meta is None:
                tx.run(
                    "MERGE (p:Paper {id: $pid}) SET p.metadata_status = 'not_found'",
                    pid=paper_id,
                )
            else:
                tx.run(
                    "MERGE (p:Paper {id: $pid}) SET p.metadata_status = 'found', "
                    "p.openalex_id = $oa, p.doi = $doi, p.year = $year, p.venue = $venue, "
                    "p.title = $title, p.referenced_works = $refs, p.matched_by = $how",
                    pid=paper_id,
                    oa=meta["openalex_id"],
                    doi=meta["doi"],
                    year=meta["year"],
                    venue=meta["venue"],
                    title=meta["title"],
                    refs=meta["referenced_works"],
                    how=meta["matched_by"],
                )
                tx.run(
                    "MATCH (p:Paper {id: $pid}) UNWIND $authors AS a "
                    "MERGE (r:Researcher {id: a.id}) SET r.name = a.name, r.orcid = a.orcid "
                    "CREATE (r)-[:AUTHORED {position: a.position}]->(p) "
                    "WITH r, a UNWIND a.institutions AS i "
                    "MERGE (inst:Institution {id: i.id}) SET inst.name = i.name, "
                    "inst.country = i.country "
                    "MERGE (r)-[aw:AFFILIATED_WITH]->(inst) "
                    "SET aw.papers = [x IN coalesce(aw.papers, []) WHERE x <> $pid] + $pid",
                    pid=paper_id,
                    authors=meta["authors"],
                )
            # Drop researchers and institutions that no paper refers to any more.
            tx.run("MATCH (r:Researcher) WHERE NOT (r)-[:AUTHORED]->() DETACH DELETE r")
            tx.run("MATCH (i:Institution) WHERE NOT ()-[:AFFILIATED_WITH]->(i) DELETE i")

        with self._driver.session(database=self._db) as session:
            session.execute_write(work)

    def set_citations(self, edges: list[tuple[str, str, str]]) -> None:
        """Replace all CITES edges. Each edge is (citing paper, cited paper, how found)."""
        rows = {}
        for citing, cited, how in edges:
            rows.setdefault((citing, cited), set()).add(how)
        params = [
            {"citing": a, "cited": b, "found_by": sorted(how)} for (a, b), how in rows.items()
        ]

        def work(tx):
            tx.run("MATCH (:Paper)-[r:CITES]->(:Paper) DELETE r")
            tx.run(
                "UNWIND $rows AS row MATCH (a:Paper {id: row.citing}), (b:Paper {id: row.cited}) "
                "CREATE (a)-[:CITES {found_by: row.found_by}]->(b)",
                rows=params,
            )

        with self._driver.session(database=self._db) as session:
            session.execute_write(work)

    def graph_counts(self) -> dict[str, int]:
        query = (
            "CALL () { MATCH (n:Paper) RETURN count(n) AS papers } "
            "CALL () { MATCH (n:Researcher) RETURN count(n) AS researchers } "
            "CALL () { MATCH (n:Institution) RETURN count(n) AS institutions } "
            "CALL () { MATCH (n:Chunk) RETURN count(n) AS chunks } "
            "CALL () { MATCH ()-[r:AUTHORED]->() RETURN count(r) AS authored } "
            "CALL () { MATCH ()-[r:CITES]->() RETURN count(r) AS cites } "
            "CALL () { MATCH (n) WHERE n:Method OR n:Dataset OR n:Problem OR n:Concept "
            "RETURN count(n) AS entities } "
            "CALL () { MATCH ()-[r]->() WHERE r.source_chunk_ids IS NOT NULL "
            "RETURN count(r) AS extracted } "
            "RETURN papers, researchers, institutions, chunks, authored, cites, entities, "
            "extracted"
        )
        return dict(self._run(query)[0])

    # Extraction ---------------------------------------------------------

    def paper_extract_fp(self, paper_id: str) -> str | None:
        records = self._run("MATCH (p:Paper {id: $pid}) RETURN p.extract_fp AS fp", pid=paper_id)
        return records[0]["fp"] if records else None

    def write_extraction(
        self,
        paper_id: str,
        extractions: list[dict],
        extractor: str,
        fingerprint: str,
        aliases: dict[str, list[str]] | None = None,
    ) -> None:
        """Replace one paper's extracted entities and relationships.

        Relationships are shared across papers; each keeps the chunk IDs that support it,
        so only this paper's chunk IDs are removed before the new ones are added.
        """
        prefix = f"{paper_id}:"
        mentions: dict[str, list[dict]] = {label: [] for label in ENTITY_TYPES}
        rels: dict[str, dict[tuple, set[str]]] = {t: {} for t in SIGNATURES}
        for x in extractions:
            for e in x["entities"]:
                names = (aliases or {}).get(f"{e['label']}|{e['id']}") or [e["name"]]
                mentions[e["label"]].append(
                    {"id": e["id"], "name": e["name"], "aliases": names, "chunk": x["chunk_id"]}
                )
            for r in x["relations"]:
                key = (r["source"]["id"], r["target"]["id"])
                rels[r["type"]].setdefault(key, set()).add(x["chunk_id"])

        def work(tx):
            for rtype in SIGNATURES:
                tx.run(
                    f"MATCH ()-[r:{rtype}]->() "
                    "WHERE any(c IN r.source_chunk_ids WHERE c STARTS WITH $prefix) "
                    "SET r.source_chunk_ids = "
                    "[c IN r.source_chunk_ids WHERE NOT c STARTS WITH $prefix] "
                    "WITH r WHERE size(r.source_chunk_ids) = 0 DELETE r",
                    prefix=prefix,
                )
            tx.run(
                "MATCH ()-[m:MENTIONED_IN]->(:Chunk)-[:PART_OF]->(:Paper {id: $pid}) DELETE m",
                pid=paper_id,
            )
            for label, rows in mentions.items():
                tx.run(
                    # Name and aliases come from resolution over the whole corpus.
                    f"UNWIND $rows AS row MERGE (e:{label} {{id: row.id}}) "
                    "SET e.name = row.name, e.aliases = row.aliases "
                    "WITH e, row MATCH (c:Chunk {id: row.chunk}) MERGE (e)-[:MENTIONED_IN]->(c)",
                    rows=rows,
                )
            for rtype, pairs in rels.items():
                src, dst = SIGNATURES[rtype]
                rows = [{"s": a, "t": b, "chunks": sorted(c)} for (a, b), c in pairs.items()]
                tx.run(
                    f"UNWIND $rows AS row MATCH (s:{src} {{id: row.s}}), (t:{dst} {{id: row.t}}) "
                    f"MERGE (s)-[r:{rtype}]->(t) "
                    "SET r.source_chunk_ids = coalesce(r.source_chunk_ids, []) + "
                    "[c IN row.chunks WHERE NOT c IN coalesce(r.source_chunk_ids, [])], "
                    "r.extractor = $extractor "
                    "SET r.support = size(r.source_chunk_ids)",
                    rows=rows,
                    extractor=extractor,
                )
            for label in ENTITY_TYPES:
                tx.run(f"MATCH (e:{label}) WHERE NOT (e)-[:MENTIONED_IN]->() DETACH DELETE e")
            tx.run(
                "MATCH (p:Paper {id: $pid}) SET p.extract_fp = $fp", pid=paper_id, fp=fingerprint
            )

        with self._driver.session(database=self._db) as session:
            session.execute_write(work)

    def extracted_edges(self) -> list[dict]:
        """Every extracted relationship, once per paper whose chunks support it."""
        out = []
        for rtype, (src, _) in SIGNATURES.items():
            source_name = "s.id" if src == PAPER else "s.name"
            records = self._run(
                f"MATCH (s)-[r:{rtype}]->(t) RETURN {source_name} AS source, t.name AS target, "
                "t.aliases AS target_aliases, r.source_chunk_ids AS chunks"
            )
            for rec in records:
                for pid in sorted({c.split(":")[0] for c in rec["chunks"]}):
                    out.append(
                        {
                            "paper_id": pid,
                            "type": rtype,
                            "source": rec["source"],
                            "target": rec["target"],
                            "target_aliases": rec["target_aliases"] or [],
                        }
                    )
        return out

    def entities(self) -> list[dict]:
        rows = []
        for label in ENTITY_TYPES:
            records = self._run(
                f"MATCH (e:{label}) RETURN e.id AS id, e.name AS name, e.aliases AS aliases"
            )
            rows += [{"label": label, **dict(r)} for r in records]
        return rows
