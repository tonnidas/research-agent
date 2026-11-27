# Research Agent: Agentic GraphRAG over a Paper Corpus

Status: draft v1. Working name: `research_agent`.

## 1. Overview

`research_agent` is a command-line tool that turns a folder of research papers
into a knowledge graph plus a vector index, then answers questions that span
many papers. Every answer cites the exact passages it used and shows the graph
path behind it. When the corpus does not support an answer, the tool says so
instead of guessing.

The project has two goals of equal weight:

- **Product:** a working, reproducible CLI research assistant that runs on a
  laptop.
- **Evidence:** a benchmark and evaluation report that measures when graph
  retrieval helps, when it does not, and by how much.

### Why not plain RAG

Plain vector RAG retrieves chunks that look similar to the question. That
works for single-passage questions and breaks for questions that need
relationships across documents, for example:

- Which methods address false negatives in graph contrastive learning?
- Which datasets were those methods evaluated on?
- Which researchers worked on both graph attention and contrastive learning?
- How do two methods differ in how they treat graph topology?

These need entities, typed relationships, multi-hop traversal, and evidence
from several papers. That is what this tool adds.

### Goals

- Build a knowledge graph from PDFs with provenance on every edge.
- Answer questions with vector, graph, hybrid, or agent-selected retrieval.
- Cite every claim, or refuse.
- Swap LLM and embedding providers (local Ollama, Anthropic, OpenAI, Groq, Bedrock) through
  config, with no code changes.
- Measure retrieval and answer quality per strategy and question type, with a
  script that regenerates the report.

### Non-goals (v1)

- User accounts, multi-user hosting, or network-exposed services. The
  FastAPI service and web UIs added in M12 are local, single-user, and bound
  to `127.0.0.1`.
- Cloud deployment.
- Corpora outside graph machine learning.
- Rule-based extraction or multi-LLM comparison (stretch goals after v1).
- Microsoft GraphRAG as a second baseline.

## 2. Usage

### Project layout

Everything lives in the repo. `config.yaml` and `.env` sit at the root; all
local and generated data goes under `data/`, which git ignores. Commands work
from any folder.

```text
research_agent/
├── config.yaml              # models, chunking, retrieval, Neo4j connection
├── .env                     # NEO4J_PASSWORD and API keys (not in git)
├── docker-compose.yml       # Neo4j, data in data/neo4j/
└── data/                    # not in git
    ├── corpus/              # user-provided PDFs
    ├── manifest.json        # per-file hash and completed pipeline stages
    ├── cache/
    │   ├── parsed/          # extracted text per paper
    │   ├── chunks/          # chunk JSON per paper
    │   ├── metadata/        # OpenAlex responses per paper
    │   └── extraction/      # raw LLM extraction output per chunk
    ├── neo4j/               # Neo4j data volume (graph and vector index)
    ├── sessions/            # saved chat transcripts
    ├── eval/
    │   ├── questions.jsonl  # benchmark questions
    │   ├── gold_edges.jsonl # hand-labeled extraction gold set
    │   └── runs/            # one folder per eval run
    └── last_answer_graph.html  # written by chat /graph
```

### Commands

All commands are `python research_agent.py <command>`.

- **`init`**: run the preflight checks, then the full build pipeline
  (section 5). It does not create `config.yaml` or `data/`. Idempotent: unchanged files are skipped
  by content hash, and an interrupted run resumes at the last completed stage.
  - `--rebuild`: drop all state and rebuild from scratch.
  - `--stage <name>`: rerun one stage for all papers (for example `extract`
    after a prompt change). Downstream stages are marked stale.
  - `--limit N`: process only the first N papers (for fast iteration).
- **`sync`**: apply corpus changes since the last run. New files are built,
  changed files are rebuilt, removed files are deleted from the graph and the
  index.
- **`status`**: print paper count, chunk count, entity and relationship counts
  by type, models in use, and files that failed or are stale.
- **Preflight checks** (no command of their own): `init`, `sync`, `ask`,
  `chat`, `explore`, `eval`, `serve`, and `mcp` first check that `data/`
  exists, that `config.yaml` exists, Neo4j connectivity and login, Ollama
  reachability and installed models, required API keys, and that the
  embedding model and dimension match the existing index. All passing prints
  one `Checks: ...` line and creates any missing subfolders of `data/`
  (`corpus/`, `cache/parsed|chunks|metadata|extraction/`, `eval/runs/`,
  `sessions/`). Any failure prints every check with a fix and stops the
  command. `init --stage embed` and `init --rebuild` ignore an index
  mismatch, since they re-embed.
- **`chat`**: start an interactive session (section 2.3).
- **`ask "<question>"`**: answer one question and exit.
  - `--strategy vector|graph|hybrid|auto` (default `auto`).
  - `--json`: print the full structured result (answer, citations, trace).
  - `--trace`: print the retrieval trace after the answer.
- **`explore "<entity>"`**: print an entity, its aliases, its neighbors grouped
  by relationship type, and the evidence passage for each edge.
  - `--hops N` (default 1).
  - `--html <file>`: write an interactive graph view to open in a browser.
- **`eval`**: run the benchmark and write a report (section 9).
  - `--strategies vector,graph,hybrid,auto,lightrag` (default: every
    implemented strategy).
  - `--questions <file>` (default `eval/questions.jsonl`).
  - `--sample N`: run a random subset for quick checks.
  - `--extraction-only`: score extraction against `eval/gold_edges.jsonl`
    without answering questions.
  - `--resume <run-id>`: continue an interrupted run. Results already in its
    `results.jsonl` are kept; only missing question and strategy pairs run.
- **`export`**: write the graph to CSV or GraphML (`--format csv|graphml`).
- **`serve`**: start the local FastAPI service on the current work
  directory (section 2.4).
  - `--port N` (default 8000). Binds to `127.0.0.1` only.
- **`ui`**: start a local web interface that talks to the `serve` API
  (section 2.4).
  - `--app streamlit|gradio` (default `streamlit`).
  - `--port N`.
  - `--api-url` (default `http://127.0.0.1:8000`).

### Chat session

- Multi-turn: follow-up questions are rewritten using the conversation before
  retrieval. "What datasets did they use?" becomes a standalone question that
  names the methods from the previous answer.
- Each answer ends with numbered citations: paper title, page, and passage.
- Slash commands:
  - `/strategy <name>`: switch retrieval strategy for the next questions.
  - `/why`: show the last trace (question type, plan, tools called, Cypher,
    matched entities, retrieved chunks, evidence check result).
  - `/sources`: print the full text of every cited passage.
  - `/graph [file]`: export the subgraph used by the last answer to HTML.
  - `/new`: start a fresh session.
  - `/save`: save the transcript to `sessions/`.
  - `/exit`: quit (the session is saved automatically).
- Rewriting runs in the chat layer for every strategy, before retrieval. It
  uses the agent model and the last three turns (each answer cut to 600
  characters); the first question is not rewritten. The trace records the
  original and standalone question, and the chat prints the standalone one
  when it differs.
- `/graph` draws the edges around the last answer's linked entities whose
  supporting passages were among its retrieved passages. With no file it
  writes `data/last_answer_graph.html`.
- Sessions are saved to `data/sessions/<start time>.json` on
  `/save`, `/new`, `/exit`, and end of input.

### Web API and UI

A small FastAPI service wraps the same Python functions the CLI uses
(pipeline, retrieval, agent, explore, eval). Both web front ends call this
API over HTTP and hold no logic of their own.

```text
Streamlit app --+
                +--HTTP--> FastAPI service --> core package --> Neo4j, models
Gradio demo ----+          (127.0.0.1:8000)
```

API endpoints (JSON, documented by FastAPI's built-in OpenAPI page):

- `GET /health`: Neo4j, Ollama, and model checks (the preflight service checks).
- `GET /status`: corpus and graph counts, stale or failed files.
- `POST /documents`: upload a PDF into `corpus/`.
- `POST /sync`: run the build pipeline for new or changed files and return a
  job ID. `GET /jobs/{id}` returns progress per stage.
- `POST /ask`: body `{question, strategy, history}`, returns answer,
  citations, graph path, and trace.
- `GET /entities/search?q=`: entity lookup by name or alias.
- `GET /entities/{id}/neighborhood?hops=`: nodes, edges, and evidence chunk
  IDs.
- `GET /chunks/{id}`: chunk text, paper, and pages (for citations).
- `GET /eval/runs` and `GET /eval/runs/{id}`: report tables and per-question
  results.

Request and response bodies are Pydantic models shared with the CLI's
`--json` output, so all three interfaces return the same structure.

Front ends:

- **Streamlit app (main UI):** a multi-page app.
  - **Library:** upload PDFs, run sync with a progress view, and see the
    status table per paper.
  - **Ask:** question box, strategy selector, answer with clickable
    citations, the trace, and the subgraph used, rendered inline with
    pyvis.
  - **Explore:** search an entity, see its neighborhood graph, click an edge
    to read its evidence passage.
  - **Evaluation:** pick a run and show the strategy and per-type tables.
- **Gradio app (demo UI):** a single chat page with a strategy dropdown,
  cited answers, and a collapsible trace, used for the demo recording.

Network exposure:

- FastAPI, Streamlit, and Gradio all bind to `127.0.0.1` by default. The
  config has no option for a wider bind, and Gradio public share links stay
  off.
- The API has no authentication because it only accepts local connections.
  To reach it from another machine, use an SSH local port forward rather
  than a wider bind.
- Neo4j's ports in `docker-compose.yml` are published to `127.0.0.1` only,
  and its password comes from the repo root's `.env` through
  `${NEO4J_PASSWORD:?set in .env}`. Authentication is never disabled.
- Neo4j Community has one database per server. The project uses one
  corpus, one container (`research-agent-neo4j`), and data in `data/neo4j/`.

### MCP server

`python research_agent.py mcp` runs an MCP server (FastMCP) over stdio. The MCP
client starts it as a subprocess, so it opens no network port and needs no
login; it writes only to stderr, since stdout carries the protocol. It reuses
the API's services, so it reads the same `config.yaml`, `.env`, and `data/`.

Tools, all read-only apart from the model calls `ask` makes:

- `ask(question, strategy, history, include_trace)`: cited answer; `history`
  holds earlier `{question, answer}` turns for follow-up rewriting.
- `search_entities(name)`: exact match and close matches by name or alias.
- `get_neighborhood(entity_id, label, hops)`: nodes and edges with evidence
  chunk IDs.
- `get_chunk(chunk_id)`: passage text, paper, and pages.
- `corpus_status()`: papers with build state, and graph counts.

Upload and sync are not exposed: they change data and can run for minutes.

### Example

```text
$ python research_agent.py ask "Which methods address false negatives in graph contrastive learning, and which datasets were they evaluated on?" --trace

Three methods in the corpus target false negatives: ProGCL [1], ... [2].
ProGCL was evaluated on Cora, CiteSeer, and PubMed [1]; ...

[1] ProGCL: Rethinking Hard Negative Mining in Graph Contrastive Learning, p.2
    "...existing GCL methods suffer from false negatives, where..."
[2] ...

Trace
  type:      aggregation + multi-hop
  entities:  False Negative Problem (Problem)
  cypher:    MATCH (pr:Problem {id:$p})<-[:ADDRESSES]-(m:Method)
             <-[:PROPOSES]-(pa:Paper)-[:EVALUATED_ON]->(d:Dataset) ...
  vector:    top-8 chunks for "false negatives contrastive"
  fusion:    RRF over 14 candidates -> 6 chunks
  evidence:  5/5 claims cited
```

The method names above are illustrative; real output depends on the corpus.

## 3. Architecture

```text
corpus/*.pdf
  --> [Parse: PyMuPDF, section detection]
  --> [Chunk: section-aware, token-bounded]
  --> [Embed: embedding model]                    --> Neo4j vector index
  --> [Metadata: OpenAlex lookup]                 --> Paper/Researcher/Institution
  --> [Extract: schema-constrained LLM extraction]
  --> [Resolve: entity resolution]                --> Method/Dataset/Problem/Concept
                                                      + provenance edges to Chunk

question
  --> [Rewrite with chat history]
  --> [LangGraph agent: classify -> plan -> retrieve -> check evidence]
        tools: vector_search, graph_query, get_evidence
  --> [Fusion: reciprocal rank fusion]
  --> [Answer with citations | Refuse]
  --> trace (saved with the answer)
```

### Package layout

```text
research_agent/
├── research_agent.py        # entry point, calls research_agent.cli:app
├── docker-compose.yml       # Neo4j
├── environment.yml          # conda env research_agent (Python 3.11)
├── pyproject.toml           # package metadata and dependencies
├── README.md
├── spec.md
├── src/research_agent/
│   ├── cli.py               # Typer commands
│   ├── config.py            # config.yaml schema (Pydantic) and loading
│   ├── workspace.py         # project paths (data/), manifest, stage tracking
│   ├── doctor.py            # preflight checks run before every command
│   ├── models.py            # LLM and embedding factory (section 8)
│   ├── db.py                # Neo4j driver, schema setup, constraints, indexes
│   ├── pipeline/
│   │   ├── parse.py
│   │   ├── chunk.py
│   │   ├── embed.py
│   │   ├── metadata.py      # OpenAlex client
│   │   ├── extract.py       # extraction schema, prompt, validation
│   │   ├── resolve.py       # entity resolution: rules, blocking, LLM decisions
│   │   └── run.py           # stage runner: fingerprints, skip, resume, errors
│   ├── retrieval/
│   │   ├── search.py        # vector + keyword passage search, reranking
│   │   ├── graph.py         # Cypher templates and Text2Cypher
│   │   ├── hybrid.py        # RRF fusion
│   │   └── evidence.py      # chunk lookup, citation formatting
│   ├── agent/
│   │   ├── state.py
│   │   ├── nodes.py
│   │   └── graph.py         # LangGraph workflow
│   ├── answer.py            # answer generation, citation check, refusal
│   ├── chat.py              # REPL, history rewriting, slash commands
│   ├── explore.py           # terminal and HTML graph views
│   ├── mcp_server.py        # MCP server over stdio
│   ├── api/
│   │   ├── app.py           # FastAPI routes
│   │   ├── schemas.py       # Pydantic request/response models
│   │   └── jobs.py          # background sync jobs and progress
│   ├── ui/
│   │   ├── client.py        # HTTP client for the API
│   │   ├── streamlit_app.py # multi-page app: Library, Ask, Explore, Evaluation
│   │   └── gradio_app.py    # single-page chat demo
│   └── eval/
│       ├── dataset.py
│       ├── extraction.py    # gold edges and extraction precision/recall/F1
│       ├── metrics.py
│       ├── judge.py         # LLM-as-judge prompts and scoring
│       ├── baselines.py     # LightRAG adapter
│       ├── runner.py        # runs strategies over questions, writes the run folder
│       └── report.py
└── tests/
    ├── fixtures/            # 3 small PDFs, expected chunks, expected edges
    └── ...
```

## 4. Data Model

### Nodes

- **Paper**: `id` (arXiv ID, or `sha256:<first 12 hex>` of the file), `title`,
  `year`, `venue`, `doi`, `openalex_id`, `file`, `file_hash`.
- **Researcher**: `id` (OpenAlex author ID), `name`, `orcid`.
- **Institution**: `id` (OpenAlex institution ID), `name`, `country`.
- **Method**: `id`, `name`, `aliases`, `description`.
- **Dataset**: `id`, `name`, `aliases`, `domain`.
- **Problem**: `id`, `name`, `aliases`, `description` (for example "false
  negatives", "over-smoothing").
- **Concept**: `id`, `name`, `aliases` (for example "graph topology",
  "message passing").
- **Chunk**: `id` (`<paper_id>:<section_idx>:<chunk_idx>`), `text`, `section`,
  `page_start`, `page_end`, `token_count`, `embedding`.

Entity IDs for Method, Dataset, Problem, and Concept are the slug of the
canonical name (`graph-attention-network`). Entity resolution decides the
canonical name.

### Relationships

From metadata (deterministic, also serves as gold labels):

- `(Researcher)-[:AUTHORED]->(Paper)`
- `(Researcher)-[:AFFILIATED_WITH]->(Institution)`
- `(Paper)-[:CITES {found_by}]->(Paper)` (only when both papers are in the
  corpus)

From LLM extraction:

- `(Paper)-[:PROPOSES]->(Method)`
- `(Paper)-[:EVALUATED_ON]->(Dataset)`
- `(Method)-[:ADDRESSES]->(Problem)`
- `(Method)-[:EXTENDS]->(Method)`
- `(Paper)-[:COMPARES_WITH]->(Method)` (baselines used in experiments)
- `(Method)-[:USES]->(Concept)`

Structural:

- `(Chunk)-[:PART_OF]->(Paper)`
- `(Chunk)-[:NEXT]->(Chunk)`
- `(Entity)-[:MENTIONED_IN]->(Chunk)` for every extracted entity

### Provenance

Every extracted relationship carries:

- `source_chunk_ids`: list of chunk IDs whose text supports the edge.
- `support`: the number of those chunks. Self-reported LLM confidence scores
  are poorly calibrated, so the count of independent supporting passages is
  used instead.

Each extracted Chunk carries `extracted_by`, the model ID that produced its
extraction, for example `ollama/gemma4:12b-mlx`. Edges are shared across
chunks, so an edge's models are those of its `source_chunk_ids`.

Changing a model never invalidates stored LLM work. Cache keys and stage
fingerprints include inputs and prompt versions, not model IDs, so existing
extractions and merge decisions are kept and only new LLM calls use the new
model. `--stage extract` or `--stage resolve` redoes that work with the
current model. Embeddings are the exception: vectors from different models
are not comparable, so changing the embedding model re-embeds the corpus.

An edge with no `source_chunk_ids` is never written. This rule is what makes
graph answers citable.

### Indexes and constraints

- Uniqueness constraint on `id` for every node label.
- Vector index `chunk_embedding` on `Chunk.embedding`, cosine similarity,
  dimension taken from the embedding model (768 for `nomic-embed-text`).
- No full-text index: entity linking matches the question against an
  in-memory catalog of entity names and aliases (section 6), which is exact
  and fast at this corpus size.

## 5. Build Pipeline

Stages run in order per paper. `manifest.json` records, per file, the content
hash and the last completed stage, with the config values that stage depended
on (for example the embedding model). A stage reruns when its inputs or its
config change.

```text
parse -> chunk -> embed -> metadata -> extract -> resolve -> index
```

- **parse**: PyMuPDF text with page numbers. Detect section headings
  (Abstract, Introduction, Method, Experiments, Related Work, References) with
  font-size and numbering heuristics. Drop the reference list from chunking
  but keep it for `CITES` matching.
- **chunk**: split within sections, never across them, at sentence
  boundaries. Target 400 tokens, overlap 50, configurable. Tokens are
  approximated as words plus punctuation, so no tokenizer model is needed.
  Keep page range per chunk. Section kinds: `front`, `abstract`,
  `introduction`, `related_work`, `method`, `experiments`, `body` (numbered
  sections with no matching keyword), `conclusion`, `back_matter`,
  `references` (not chunked), `appendix`, and `page` (fallback).
- **embed**: batch-embed chunks with the configured model. Store vectors on
  `Chunk` nodes.
- **metadata**: look up the paper in OpenAlex by its arXiv DOI
  (`10.48550/arXiv.<id>`), falling back to a title search that only accepts a
  result with title similarity of at least 0.9. Write Paper properties (year,
  venue, DOI, OpenAlex ID), Researcher, Institution, `AUTHORED {position}`,
  and `AFFILIATED_WITH {papers}`. Not-found papers are marked
  `metadata_status: 'not_found'` and still count as built. The raw OpenAlex
  response is cached, so parser changes do not refetch; `--stage metadata`
  does. Rate-limit and server errors are retried 3 times with backoff.
- **citations** (after all papers): rebuild every `CITES` edge between corpus
  papers. An edge is found either by OpenAlex `referenced_works` or by the
  cited paper's title appearing in the citing paper's reference list.
  OpenAlex often links a reference to a different version of a paper
  (preprint vs. proceedings), so the title match finds edges it misses. Each
  edge records `found_by`.
- **extract**: run schema-constrained extraction (structured output against a
  Pydantic schema) on each chunk whose section kind is in
  `extraction.section_kinds` (default: abstract, introduction, method, body,
  experiments, conclusion, page). Related work and appendices are left out
  because the model attributes other papers' methods to the paper itself.
  - **Validation:** an entity is kept only if its name appears in the chunk
    text (8 words at most). A relationship is kept only if both endpoints
    have the type its signature requires (`PROPOSES`, `EVALUATED_ON`, and
    `COMPARES_WITH` start at the paper). An endpoint named only in a
    relationship is added as an entity if it is grounded. Self-loops and
    duplicates are dropped. Drop counts by reason go into the manifest.
  - **Caching:** results are cached per chunk, keyed by the prompt version,
    model, paper title, and chunk text, and saved after every chunk, so an
    interrupted run repeats at most one call. Stages after `--stage embed`
    rewrite extraction from this cache; only `--stage extract` calls the LLM
    again.
  - **Invalid output** is retried once, then counted as `invalid_output` and
    not cached, so the next run tries again.
  - The extractor role has `max_tokens: 2048`; without a cap, local models
    occasionally generate structured output that never ends.
- **resolve** (once over the corpus, after every paper is extracted): merge
  entity mentions into canonical entities (section 5.1), then write each
  paper's resolved entities and relationships to the graph. A paper is
  rewritten only when its resolved output changes, which is tracked with a
  fingerprint on the Paper node. `--stage resolve` discards cached merge
  decisions and rewrites every paper.

### Entity resolution

Graph traversal fails if one concept is split across several nodes, so
resolution is its own stage with its own metric.

Resolution only merges entities with the same label; a name extracted as both
a Method and a Concept stays two nodes.

1. **Rules, merged directly:**
   - Same name after removing case and punctuation, or after removing a
     plural `s` (`GCN`, `GCNs`; `ProGCL-mix`, `ProGCLmix`; `CIFAR-10`,
     `CIFAR10`).
   - Abbreviations the corpus defines, such as "Graph Attention Networks
     (GAT)". The short form must match the long form by Schwartz-Hearst
     matching (its characters appear in order, the first starting a word). A
     long form defined with two different abbreviations is ambiguous and
     skipped ("graph contrastive learning (GCL)" is the field, "(GraphCL)" is
     one method).
2. **Blocking:** embed one name per group and pair each group with its 3 most
   similar groups of the same label, if cosine similarity is at least
   `resolution.similarity_threshold` (0.88).
3. **Family variants are never merged:** a name that is another name plus a
   separator or suffix, such as `GCA` and `GCA-T`, or `ProGCL` and
   `ProGCL-weight`. The LLM merged these in testing.
4. **LLM decision:** each remaining pair goes to the extractor model with a
   passage for each name, asking whether they are the same thing. Decisions
   are cached in `cache/resolution.json`, keyed by label and names.
5. **Canonical node:** the most mentioned surface form becomes the name and ID;
   every surface form is kept in `aliases`. All merges are listed in
   `cache/resolution_merges.json` for review.

Config: `resolution: {enabled, similarity_threshold, llm_confirm}`. With
`enabled: false` every extracted name is its own node; with
`llm_confirm: false` only the rules run. Turning resolution off is one of the
experiments.

## 6. Retrieval

All strategies return the same structure: a ranked list of chunks with scores,
plus the entities and graph paths that led to them. The answer step only ever
sees chunks, so citations always point to real text.

- **Passage search** (used by vector, hybrid, and auto): vector search over
  chunk embeddings merged by reciprocal rank fusion with Lucene keyword
  search (full-text index `chunk_text`, `english` analyzer). Set
  `retrieval.keyword: false` for vector only.
- **Reranking** (optional, `retrieval.reranker`): each strategy gathers
  `retrieval.candidates` passages (default 50), a cross-encoder reorders
  them against the question, and the top k go to the answer step. Supported:
  Bedrock rerank models, for example `cohere.rerank-v3-5:0`.
- **vector**: passage search for the question, top-k chunks (default k = 8).
- **graph**:
  1. **Link entities:** find catalog names and aliases (extracted entities,
     paper titles, researcher names) that appear in the question as whole
     words. Overlapping matches keep the longest; names of 1-2 characters
     must match case-sensitively.
  2. **Answer type:** the label whose keyword comes first in the question
     ("Which *datasets* ... methods ...") is the asked-for label.
  3. **Template queries** over the traversable relationships (`PROPOSES`,
     `EVALUATED_ON`, `COMPARES_WITH`, `ADDRESSES`, `EXTENDS`, `USES`,
     `AUTHORED`, `AFFILIATED_WITH`, `CITES`):
     - paths of 1-3 hops from each linked entity;
     - shortest paths (up to 4 hops) between each pair of linked entities;
     - paths between a pair that pass through a node of the asked-for label
       ("datasets used by both GAT and GRACE").
  4. **Ranking:** paths score higher when they end at the asked-for label,
     pass through other linked entities, or connect two of them, and lower
     per hop and when they wander into researchers or institutions the
     question did not ask about. The top 12 paths are kept.
  5. **Text2Cypher**, only when no template returns a path: the agent model
     writes one query from the graph schema. It must start with `MATCH` or
     `WITH`, may not contain write or admin keywords (`CREATE`, `MERGE`,
     `DELETE`, `SET`, `CALL`, ...), gets `LIMIT 50` if it has none, and runs
     in a read-only session with a 5-second timeout. Neo4j itself rejects
     writes in a read session.
  6. **Evidence:** the `source_chunk_ids` of every relationship on the kept
     paths, weighted by path score; `AUTHORED` uses the paper's first
     chunk, which holds the author list. The top k chunks are the passages.
  7. **Graph facts:** each relationship on the kept paths is listed for the
     answer step with the passage numbers that state it, so the model can
     connect papers while still citing passages. Facts whose passages are
     not among the top k are dropped, so every fact shown is citable.
- **hybrid**: run vector and graph with 2k candidates each, merge with
  reciprocal rank fusion (`score = sum(1 / (60 + rank))`), keep the top k.
  The trace records each chunk's rank in each list.
- **auto**: the agent chooses (section 7).

### Answer and citation rules

- The answer prompt receives numbered chunks and must cite chunk numbers for
  every factual sentence.
- A post-check parses the answer into claims and verifies each claim has at
  least one citation that points to a provided chunk. Uncited claims trigger
  one regeneration, then are removed.
- If retrieval returns nothing relevant, or the evidence check fails twice,
  the tool refuses: it states that the corpus does not support an answer and
  lists the closest entities or passages it found.
- A refusal is an answer whose first word is `NOT_SUPPORTED`; an explanation
  after it is allowed.
- Bracketed labels that cite no passage, such as `[Graph facts]`, are
  removed and reported as a warning.

## 7. Agent

The agent is a LangGraph state machine.

```text
rewrite -> classify -> plan -> retrieve -> check_evidence --ok--> answer
                         ^                      |
                         +----- replan (max 2) -+--fail--> refuse
```

- **State**: question, rewritten question, chat history, question type,
  linked entities, plan, retrieved chunks, graph paths, evidence verdict,
  answer, trace.
- **classify**: one of `lookup`, `multi_hop`, `aggregation`, `comparison`,
  `open` (summary-style).
- **plan**: choose tools and their order. Default policy, which the LLM can
  override with a stated reason:
  - `lookup` and `open`: vector first.
  - `multi_hop` and `aggregation`: graph first, vector for supporting text.
  - `comparison`: graph for both entities, vector for each.
- **tools**: `vector_search(query, k)`, `graph_query(template | cypher,
  params)`, `get_evidence(edge_or_entity_ids)`, `link_entities(text)`.
- **check_evidence**: an LLM judge decides whether the chunks are enough to
  answer. If not, it names what is missing and the agent replans, at most two
  times.
- **trace**: every step, tool call, Cypher query, and token count is
  recorded and shown by `--trace` and `/why`.

Implemented in M9 (`agent.py`):

- classify and the plan override are one structured call; the plan is the
  default policy unless the classifier gives an override with a reason.
- check_evidence returns `enough`, what is `missing`, and up to two search
  queries; replan adds a vector search for each and checks again.
- When the evidence check still fails after two replans, the agent refuses
  without calling the answer model.
- rewrite runs in the chat layer (section 2), not in the agent graph, so it
  applies to every strategy.
- The trace lists each step with its timing, and the agent's token count is
  added to the answer's in eval.

## 8. Model Layer

One config section per role. `models.py` maps each role's provider to a
LangChain chat model class (`ChatOllama`, `ChatAnthropic`, `ChatOpenAI`,
`ChatGroq`, `ChatBedrockConverse`) and
builds the matching `neo4j-graphrag` LLM class where the library needs one.
Hosted providers are optional extras: `pip install -e ".[anthropic]"`,
`".[openai]"`, `".[groq]"`, or `".[bedrock]"`. Groq has no embeddings API, so embeddings
stay on Ollama or OpenAI.

```yaml
models:
  answer:     { provider: ollama,    model: gemma4:12b-mlx, reasoning: false }
  agent:      { provider: ollama,    model: gemma4:12b-mlx, reasoning: false }
  extractor:  { provider: ollama,    model: gemma4:12b-mlx, reasoning: false }
  judge:      { provider: anthropic, model: <model-id> }
  embeddings: { provider: ollama,    model: nomic-embed-text }

ollama:    { base_url: http://127.0.0.1:11434 }
retrieval: { top_k: 8, keyword: true, reranker: null, candidates: 50 }
# reranker: { provider: bedrock, model: cohere.rerank-v3-5:0 }
metadata:  { enabled: true, mailto: null }   # mailto: optional contact email for OpenAlex
extraction: { enabled: true, section_kinds: [abstract, introduction, method, body, experiments, conclusion, page] }
resolution: { enabled: true, similarity_threshold: 0.88, llm_confirm: true }
anthropic: { api_key_env: ANTHROPIC_API_KEY }
openai:    { api_key_env: OPENAI_API_KEY }
groq:      { api_key_env: GROQ_API_KEY }
bedrock:   { region: null, profile: null }   # null: AWS_REGION / AWS_PROFILE
```

- Supported providers in v1: `ollama`, `anthropic`, `openai`, `groq`, `bedrock`.
- API keys come from environment variables only, never from the config file.
- Cloud subscriptions such as ChatGPT, Codex CLI, or Claude Code are not APIs
  this tool can call. Hosted providers need API keys.
- `reasoning` turns a model's "thinking" mode on or off where the provider
  supports it; omit it to keep the model default. LLM roles default to off,
  since thinking adds latency without improving cited answers much.
- Embedding models with task prefixes get them applied automatically
  (`search_document: ` and `search_query: ` for `nomic-embed-text`).
- Changing the embedding model requires re-embedding the corpus. The
  preflight checks and `init` detect the mismatch and refuse to mix vectors; run
  `init --stage embed` (without `--limit`) to re-embed every paper.
- Every answer and eval run records the model IDs used.

## 9. Evaluation

### Corpus

- About 50 graph-ML papers (graph contrastive learning, GNNs, graph
  attention, graph embedding, graph transformers).
- Development starts with 5 papers, then 30, then 50.
- Current corpus: 50 papers. The 5 seed papers plus 45 on GNN architectures,
  node embeddings, graph self-supervised learning, graph transformers, and
  benchmarks.

### Benchmark questions

`eval/questions.jsonl`, one question per line:

```json
{"id": "q06", "type": "multi_hop", "question": "In ProGCL's experiments, which base GCL models are used for inductive and for transductive tasks?", "answer": "GRACE is the base model for inductive tasks and GCA for transductive tasks.", "gold_evidence": [{"paper_id": "2110.02027", "quote": "we adopt GRACE as base model"}, {"paper_id": "2110.02027", "quote": "For transductive tasks, we adopt GCA as base model"}]}
{"id": "q17", "type": "unanswerable", "answerable": false, "question": "What learning rate did the authors use to fine-tune BERT on SQuAD?"}
```

- `gold_evidence` holds short quotes from the papers, not chunk IDs. At eval
  time each quote is matched (ignoring case and whitespace) against the
  current chunks, so the benchmark stays valid when chunking changes. Quotes
  that match no chunk are listed as warnings in the report.
- A `gold_path` field (expected graph path) for scoring graph paths is not
  implemented yet; path quality is visible in each record's `graph_paths`.

- Target 80 hand-checked questions, about 16 per type: `lookup`,
  `multi_hop`, `aggregation`, `comparison`, `unanswerable`.
  Current: 80 questions, 16 per type.
- Corpus-wide questions ("which papers in the corpus...") must be rechecked
  when papers are added. q09 and q10 were narrowed to named papers when the
  corpus grew to 30.
- Questions are written against the corpus, then checked by hand against the
  source papers.

### Extraction gold set

- Authorship and affiliation edges come from OpenAlex, so they are gold for
  free.
- `PROPOSES`, `EVALUATED_ON`, `ADDRESSES`, and `COMPARES_WITH` are labeled by
  hand for 20 papers in `eval/gold_edges.jsonl`, one edge per line:

```json
{"paper_id": "2006.04131", "type": "EVALUATED_ON", "source": "paper", "target": "Pubmed", "aliases": ["PubMed"]}
{"paper_id": "2110.02027", "type": "ADDRESSES", "source": "ProGCL", "source_aliases": ["ProGCL-mix"], "target": "false negatives"}
```

- `source` is `"paper"` for relationships that start at the paper. Names are
  compared after the same normalization as entity IDs, against `aliases` and
  the extracted entity's aliases.
- Only the papers and relationship types present in the file are scored.
  Precision assumes the file lists every true edge for each covered paper and
  type. `eval --extraction-only` scores extraction without running the
  question benchmark.

### Metrics

- **Recall@5**: share of gold evidence quotes with at least one matching
  chunk in the top 5 retrieved chunks, averaged over answerable questions.
- **MRR**: mean of `1 / rank` of the first retrieved chunk that matches any
  gold quote (0 if none).
- **Correctness**: judge score against the reference answer, 0, 0.5, or 1.
- **Faithfulness**: share of answer sentences supported by any chunk provided
  to the answer step.
- **Citation accuracy**: share of (sentence, cited chunk) pairs where the
  cited chunk supports the sentence.
- Correctness, faithfulness, and citation accuracy come from one judge call
  per answer, using structured output. An answerable question that is
  refused scores correctness 0.
- **Correct refusal rate**: share of unanswerable questions refused.
- **False refusal rate**: share of answerable questions refused.
- **Latency**: p50 and p95 seconds per question.
- **Tokens**: input and output tokens per question.
- **Extraction**: precision, recall, and F1 per relationship type against the
  gold set.
- **Entity resolution**: duplicate rate (share of gold entities split across
  more than one node).

### Judge reliability

The judge uses a different model from the answer model where possible; the
report warns when they are the same. Each run writes 20 randomly sampled
sentence judgments to `judge_sample.jsonl` with `human_agrees: null`. Filling
in that field by hand gives the agreement rate.

### Experiments

- **Retrieval strategy**: vector vs. graph vs. hybrid vs. auto vs. LightRAG,
  all metrics, reported per question type. LightRAG does not expose chunk IDs
  in the same form, so it is scored on answer-level metrics only.
- **Hop depth**: one-hop vs. multi-hop graph retrieval on `multi_hop`
  questions.
- **Entity resolution**: off vs. on, measured by duplicate rate and
  multi-hop Recall@5.
- **Refusal**: correct and false refusal rates for every strategy.
- **Cost**: latency and tokens for every strategy.

### Report

`eval` writes `eval/runs/<timestamp>/` with:

- `results.jsonl`: every question, strategy, answer, citations, trace, and
  scores.
- `report.md`: config and model IDs, a table of strategy against metric, the
  same table per question type, extraction scores, judge agreement, and the
  10 largest failures with traces.
- `summary.json`: the same numbers, machine-readable.
- `judge_sample.jsonl`: judgments to check by hand.

The report includes the cases where vector retrieval wins. Rerunning `eval`
with the same config, corpus, and question file regenerates the same tables
(LLM sampling uses temperature 0).

## 10. Tech Stack

- Python 3.11 in the conda environment `research_agent`. Dependencies are
  declared in `pyproject.toml` and installed with `pip install -e ".[dev]"`.
- CLI: Typer, with Rich for terminal output.
- Graph and vector store: Neo4j 5 in Docker, with the built-in vector index.
- Graph RAG library: `neo4j-graphrag` (schema-guided KG builder, retrievers).
- Agent: LangGraph, LangChain chat models.
- PDF parsing: PyMuPDF.
- Metadata: OpenAlex REST API.
- Default local models: `gemma4:12b-mlx` (LLM), `nomic-embed-text` (embeddings),
  served by Ollama.
- Baseline: LightRAG.
- HTML graph views: pyvis.
- Web API: FastAPI with Uvicorn.
- Web UIs: Streamlit (main app), Gradio (chat demo).
- Tests: pytest.

## 11. Setup (README Outline)

1. Install Docker Desktop and Ollama.
2. `ollama pull gemma4:12b-mlx` and `ollama pull nomic-embed-text`.
3. `conda env create -f environment.yml` (first time) or
   `conda activate research_agent && pip install -e ".[dev]"`.
4. `mkdir -p data/corpus` (`data/` is not in git) and put PDFs there.
5. Put `NEO4J_PASSWORD` in `.env` at the repo root, then start Neo4j from the
   root: `docker compose up -d`.
6. Start Ollama (`ollama serve`, or the desktop app).
7. Export API keys for any hosted provider in `config.yaml`.
8. `python research_agent.py init` (it runs the preflight checks first).
9. Optional web UI: in one terminal `python research_agent.py serve`, in a
   second `python research_agent.py ui` (Streamlit) or
   `python research_agent.py ui --app gradio`.

## 12. Testing

- Unit tests for chunking, manifest stage tracking, RRF fusion, citation
  parsing, metric functions, and Cypher template rendering.
- Pipeline test on 3 fixture PDFs with a fake LLM that returns recorded
  extraction output, so tests run offline and fast.
- Integration test (marked, needs Neo4j): build the fixture corpus, run one
  question per strategy, assert that every citation points to a real chunk.

## 13. Risks

- **Local extraction is slow and noisy**: restrict extraction to key
  sections, cache raw output, start with 5 papers, and allow a hosted
  extractor through config.
- **Entity fragmentation breaks multi-hop**: resolution is a separate stage
  with its own metric and experiment.
- **Text2Cypher produces bad queries**: templates first, read-only execution,
  row limits, timeouts, and the failure is visible in the trace.
- **Judge bias**: separate judge model and a hand-checked agreement sample.
- **PDF section detection fails on some layouts**: fall back to page-based
  chunks and log the paper in `status`.
- **Scope creep**: the non-goals list is binding for v1.

## 14. Milestones

Each milestone ends with something that runs and one result worth writing
down. Notes go in `notes/MXX.md`: what was built, what was learned, and what
surprised you.

### M0: Skeleton and Environment

- **Build:** repo layout, `environment.yml` and `pyproject.toml` for the
  `research_agent` conda env (Python 3.11), Typer CLI with stub commands,
  `config.yaml` loading and validation, `docker-compose.yml` for Neo4j,
  `doctor`.
- **Done when:** `doctor` reports Neo4j, Ollama, and both models as OK.
  (Later, `doctor` was replaced by preflight checks that every command runs.)
- **Learn:** Neo4j basics in the browser console, the Ollama HTTP API, Typer.

### M1: Parse and Chunk

- **Build:** `init` runs `parse` and `chunk` on PDFs in `corpus/`, writes the
  cache and `manifest.json`, resumes after interruption. `status` shows
  counts.
- **Done when:** 5 papers produce section-labeled chunks with page ranges,
  and rerunning `init` skips them.
- **Learn:** how messy PDF text is, and how section boundaries change chunk
  quality.

### M2: Vector RAG Baseline

- **Build:** `models.py` factory, `embed` stage, Neo4j vector index,
  `ask --strategy vector` with numbered citations.
- **Done when:** a question about one of the 5 papers returns a cited answer
  whose citations point to real chunks.
- **Learn:** embeddings, vector indexes, grounding prompts.

### M3: Evaluation Harness First

- **Build:** question file format, `eval` with Recall@5, MRR, correctness,
  faithfulness, citation accuracy, latency, and `report.md`. Write 20
  questions for the 5-paper corpus.
- **Done when:** `eval --strategies vector` produces a report. This is the
  baseline every later milestone is measured against.
- **Learn:** retrieval metrics, LLM-as-judge, why the eval must exist before
  the feature it measures.

### M4: Metadata Graph

- **Build:** `metadata` stage with OpenAlex, Paper, Researcher, Institution,
  `AUTHORED`, `AFFILIATED_WITH`, `CITES`, Chunk `PART_OF` and `NEXT`.
- **Done when:** Cypher in the Neo4j console answers "who authored which
  papers" for the corpus.
- **Learn:** property graph modeling, Cypher `MATCH` and paths.

### M5: LLM Extraction with Provenance

- **Build:** extraction schema, Pydantic validation, `extract` stage with
  caching, edges written with `source_chunk_ids`. Hand-label gold edges for
  the 5 papers.
- **Done when:** extraction precision and recall per relationship type are in
  the report.
- **Learn:** schema-constrained extraction, structured output, why provenance
  must be designed in from the start.

### M6: Entity Resolution

- **Build:** `resolve` stage (normalize, block, LLM decide), aliases on
  canonical nodes, config switch to disable it.
- **Done when:** duplicate rate with and without resolution is measured on
  the 5-paper corpus.
- **Learn:** entity resolution trade-offs, precision vs. recall of merges.

### M7: Graph Retrieval and Explore

- **Build:** entity linking, Cypher template library, Text2Cypher fallback,
  `ask --strategy graph`, `explore` with `--html`.
- **Done when:** a multi-hop question returns a cited answer with its graph
  path, and `explore` renders an entity neighborhood.
- **Learn:** multi-hop traversal, query templates vs. generated Cypher.

### M8: Hybrid Retrieval

- **Build:** RRF fusion, `ask --strategy hybrid`. Scale the corpus to 30
  papers and the benchmark to 40 questions.
- **Done when:** the report compares vector, graph, and hybrid per question
  type. This is the first real result.
- **Learn:** rank fusion, where each strategy wins and loses.

### M9: Agent

- **Build:** LangGraph workflow (classify, plan, retrieve, check evidence,
  answer or refuse), trace recording, `ask --strategy auto --trace`.
- **Done when:** `auto` is in the report, including correct and false
  refusal rates on unanswerable questions.
- **Learn:** LangGraph state machines, tool calling, evidence checking.

### M10: Chat

- **Build:** `chat` REPL, history-aware question rewriting, slash commands,
  saved sessions.
- **Done when:** a three-turn conversation with follow-up pronouns resolves
  correctly and `/why` shows each trace.
- **Learn:** conversational query rewriting, session state.

### M11: Full Benchmark and Experiments

- **Build:** corpus to 50 papers, benchmark to 80 questions, extraction gold
  set to 20 papers, LightRAG baseline, hop-depth and resolution ablations,
  judge agreement check.
- **Done when:** `report.md` covers every experiment in section 9.
- **Learn:** experiment design, ablations, reporting negative results.

### M12: FastAPI Service and Streamlit and Gradio Front Ends

- **Build:** `sync`, then the `serve` command with the endpoints in section
  2.4, shared Pydantic schemas, background sync jobs, and API tests with
  FastAPI's test client. Then the `ui` command, a Streamlit app (Library, Ask, Explore,
  Evaluation pages), and a Gradio chat demo, both calling the API. Update the
  README and record the demo through the UI.
- **Done when:** in the Streamlit app, a user can upload a PDF, sync it, ask
  a cross-paper question, open its citations and subgraph, and view the
  latest eval report; the Gradio demo answers the same question with a
  trace; every listener shows `127.0.0.1`.
- **Learn:** designing an API over an existing core, long-running jobs
  behind HTTP, keeping UI code thin, Streamlit session state and reruns,
  Gradio components.

### M13: Packaging and Write-Up

- **Build:** `export`, README with setup, tests passing, a terminal
  recording of a demo, a short write-up of design decisions, results, and
  limitations.
- **Done when:** a fresh clone reaches a working `chat` by following the
  README alone.
- **Learn:** making a project reproducible for someone else.
