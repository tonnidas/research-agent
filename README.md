# research_agent

A GraphRAG research assistant for a corpus of research papers. It builds a knowledge graph and a vector index from the PDFs, then answers questions that span many papers. Every answer cites the passages it used, or says the papers do not support an answer.

## How It Works

```text
data/corpus/*.pdf --> parse --> chunk --> embed --> extract --> resolve --> Neo4j
                                                                            |
message --> chat agent --search_papers--> adaptive retrieval <--------------+
                                          (vector + keyword + graph, rerank)
                                      --> answer with citations, or a refusal
```

## Project Layout

```text
research_agent/
├── research_agent.py      # CLI entry point
├── config.yaml            # models, retrieval, and Neo4j settings
├── .env                   # NEO4J_PASSWORD and API keys (not in git)
├── docker-compose.yml     # Neo4j
├── src/research_agent/
│   ├── cli.py             # every command
│   ├── api_server.py      # FastAPI service for the web UI (read-only for the corpus and Neo4j)
│   ├── streamlit_app.py   # Streamlit web UI
│   ├── mcp_server.py      # MCP server over stdio, for MCP clients
│   ├── core/              # config, models, Neo4j store and graph schema, data paths, preflight checks
│   ├── ingest/            # parse, chunk, metadata, extract, resolve, the build manifest, run
│   ├── retrieval/         # passage and graph search, adaptive strategy, answer step, corpus read functions
│   ├── chat/              # chat agent, chat history (data/chat.json)
│   └── eval/              # benchmark and report
├── tests/
└── data/                  # everything local (not in git)
    ├── corpus/            # your PDFs
    ├── cache/             # parsed text, chunks, metadata, extractions, the FastEmbed reranker model
    ├── neo4j/             # database files
    ├── eval/              # questions, gold edges, runs
    ├── manifest.json      # build state per PDF
    └── chat.json          # the chat history (web UI)
```

## Setup

1. Create the conda environment and install the package:

   ```bash
   conda env create -f environment.yml   # first time only
   conda activate research_agent
   pip install -e ".[dev]"
   ```

2. Pull the Ollama models `config.yaml` uses:

   ```bash
   ollama pull nomic-embed-text
   ollama pull gemma4:12b-mlx
   ollama pull qwen3:8b
   ```

3. Create `.env` in the repo root. Set the Neo4j password (at least 8 characters) before step 4: Neo4j stores it on first start, and changing it later has no effect. Add the API key a provider in `config.yaml` needs, under its usual name.

   ```bash
   NEO4J_PASSWORD=<at least 8 characters>
   # OPENAI_API_KEY=...  (only for providers that read an API key)
   ```

   Run `chmod 600 .env` so only you can read it.

4. Review `config.yaml`. Each model role names a LangChain provider (`bedrock_converse`, `ollama`, `openai`, `anthropic`, `groq`, `google_genai`, ...), a model, and `params` for that provider. Install the provider's package (`pip install langchain-<provider>`). `config.yaml` runs fully local: `gemma4:12b-mlx` in Ollama answers, runs the agent, and extracts; `qwen3:8b` in Ollama judges; `nomic-embed-text` in Ollama embeds; and `BAAI/bge-reranker-v2-m3-int8` reranks through FastEmbed. To use Amazon Bedrock instead, set the chat roles to `provider: bedrock_converse` (for example `us.anthropic.claude-sonnet-5-5` with `params: {region_name: us-west-2, max_tokens: 1024}`) and the reranker to `provider: bedrock`, `model: cohere.rerank-v3-5:0`, `params: {region_name: us-west-2}`; this needs AWS credentials. Every setting is listed in [Configuration](#configuration).

5. Create the data folder (`data/` is not in git) and start Neo4j 5.26 Community (container `research-agent-neo4j`, published on `127.0.0.1` only: 7474 console, 7687 Bolt; data in `data/neo4j/`):

   ```bash
   mkdir -p data/corpus
   docker compose up -d
   ```

There is no separate check command: every command except `status` runs the [preflight checks](#preflight) first and stops with how to fix any failure.

## Configuration

`config.yaml` in the repo root holds every setting:

- **Models per role** (`models:`), each with `provider` (a LangChain provider name for `init_chat_model`, or for `init_embeddings` in the `embeddings` role), `model`, and `params` (passed as-is to the provider's model class, for example `region_name` and `max_tokens` for Bedrock, or `num_predict` and `reasoning` for Ollama):
  - `answer`: writes the cited answer.
  - `agent`: the chat agent (tool calls, and the standalone question for `search_papers`), plus the `adaptive` strategy's classify and evidence-check calls and Text2Cypher.
  - `extractor`: extracts entities and relationships during ingest, and confirms entity merges.
  - `judge`: scores answers in eval; best a different model from `answer`.
  - `embeddings`: any provider `init_embeddings` supports; changing it means re-embedding with `ingest --rebuild`.
  - `reranker` (optional): reorders the fused candidates before the `top_k` cut. `bedrock` (Cohere Rerank, with `params: {region_name: ...}`) or `fastembed` (a local ONNX cross-encoder, for example `BAAI/bge-reranker-v2-m3-int8`; preflight only checks the name, and the model, 0.57 GB for that one, downloads into `data/cache/fastembed/` on the first rerank). LangChain has no common reranker factory, so these two are the only providers. Without it, passages keep the RRF order.
- **Retrieval:** `top_k` (passages sent to the answer model) and `candidates` (passages each search gathers before fusion, reranking, and the `top_k` cut; the same with or without a reranker).
- **Build:** `chunking` (passage size and overlap), `extraction` (on or off, and which section kinds), `resolution` (on or off, similarity threshold, LLM confirmation), and `metadata` (OpenAlex on or off).
- **Neo4j:** `uri`. The user (`neo4j`), the password variable (`NEO4J_PASSWORD` in `.env`), and the database (`neo4j`) are fixed by `docker-compose.yml`.

Changing a chat model keeps all existing work: only new LLM calls use it.

## Preflight

Runs at the start of `ingest`, `eval`, `serve`, and `mcp` (not `status`), before any other work.

1. **Data:** `data/` must exist. If not, the check fails with "Create it and add PDFs: `mkdir -p data/corpus`".
2. **Config:** `config.yaml` must exist in the repo root; the check lists the providers it uses. A missing file fails with "Restore it with `git checkout config.yaml`". Invalid YAML or settings stop the command with a config error before the checks.
3. **Neo4j:** `NEO4J_PASSWORD` must be set (from `.env`), the login must work, and the version must be 5.11 or later (native vector indexes).
4. **Models:** every role's model client is built, without a model call. An unknown provider, a missing provider package, or a missing API key fails here. An expired AWS token shows up only on the first Bedrock call.
5. **Ollama:** only if a role uses Ollama. The server must be reachable (`params.base_url`, default `http://127.0.0.1:11434`) and every Ollama model in the config pulled.
6. **Embedding index:** the Neo4j vector index must have been built with the configured embedding model and dimension (skipped before the first build). `ingest --rebuild` ignores a mismatch, since it re-embeds.
7. **All pass:** the app prints one line, for example `Checks: Data ok, Config ok, Neo4j ok, Models ok, Ollama ok, Model gemma4:12b-mlx ok, Model nomic-embed-text ok, Model qwen3:8b ok, Embedding index ok`, and creates any missing subfolders of `data/`:
   - `data/corpus/`
   - `data/cache/parsed/`, `data/cache/chunks/`, `data/cache/metadata/`, `data/cache/extraction/`
   - `data/eval/runs/`

   (`data/neo4j/` is created by `docker compose up -d`.)
8. **Any fail:** the app prints every check in a table, then "How to fix" for each failure, and exits with code 1 without doing anything else.

`mcp` prints the checks to stderr, because stdout carries the MCP protocol.

## Run

Put PDFs in `data/corpus/`, then:

```bash
python research_agent.py ingest                # build the graph and index
python research_agent.py serve                 # API and web UI: http://127.0.0.1:8501
```

| Command | What it does |
|---|---|
| `ingest` | Build new and changed PDFs in `data/corpus/` and remove deleted ones; `--rebuild` rebuilds every paper. |
| `status` | Per-paper build status and counts. |
| `eval` | Run the benchmark in `data/eval/` and write a report. |
| `serve` | Local API (`127.0.0.1:8000`, docs at `/docs`) and the Streamlit app (`127.0.0.1:8501`). |
| `mcp` | MCP server over stdio, for MCP clients. |

Each command has its own section below, step by step. Paths are relative to the repo root; models are the ones in the current `config.yaml`.

## Ingest

1. The user adds, replaces, or deletes PDFs in `data/corpus/` and runs `ingest`.
2. The app loads `config.yaml` and `.env` and runs the preflight checks (see Preflight). It does not create `config.yaml` or `data/`.
3. For each deleted file, the app removes the paper from Neo4j: its `Paper` node, its `Chunk` nodes and their index entries, its share of `source_chunk_ids` on edges, and any entities, researchers, and institutions left orphaned. It also deletes the paper's cache files and manifest entry.
4. For each remaining PDF, it compares fingerprints in `data/manifest.json` and skips stages that are already done, so only new or changed files (by content hash) are rebuilt. With `--rebuild`, it first deletes the manifest and the parse and chunk caches, so every paper is rebuilt; the metadata and extraction caches are kept, so no OpenAlex or LLM calls repeat.
5. **Parse:** PyMuPDF reads the text and splits it into sections (abstract, method, experiments, and so on) into `data/cache/parsed/`.
6. **Chunk:** it cuts sections into passages of about 400 tokens with 50 tokens of overlap, inside section boundaries, into `data/cache/chunks/`.
7. **Embed:**
   - `nomic-embed-text`, running locally in Ollama, turns each passage into a 768-dimension vector.
   - The app writes each passage to Neo4j as a `Chunk` node (text, section, pages, vector), linked to its `Paper` node and to the next chunk.
   - Neo4j's built-in vector index `chunk_embedding` (cosine) and full-text index `chunk_text` (BM25, `english` analyzer) cover these nodes. There is no separate vector store such as FAISS or ChromaDB.
8. **Metadata:** it looks up each paper on OpenAlex and writes `Researcher` and `Institution` nodes with `AUTHORED`, `AFFILIATED_WITH`, and `CITES` edges; responses are cached in `data/cache/metadata/`.
9. **Extract:**
   - One LLM call per passage (extractor model: `gemma4:12b-mlx` in Ollama, structured JSON) lists Methods, Datasets, Problems, and Concepts and the relationships between them: PROPOSES, EVALUATED_ON, COMPARES_WITH, ADDRESSES, EXTENDS, and USES.
   - The app drops entities not found in the text and relationships of the wrong type.
   - Results are cached per passage, with the model that produced them, in `data/cache/extraction/`.
10. **Resolve** (once over all papers):
   - It merges duplicate names: rules first (variants, abbreviations), then embedding similarity confirmed by an LLM call. Decisions are cached in `data/cache/resolution.json`.
   - It writes entity nodes and relationship edges to Neo4j. Each edge stores `source_chunk_ids`, the passages that state it.
11. It prints a table of stages run or skipped, the graph counts, and the list of removed files.

## Strategies (eval)

`eval` compares three strategies on the same questions: `vector`, `hybrid`, and `adaptive`. Each runs the steps below. The chat agent's `search_papers` tool runs the `adaptive` strategy (Chat step 2).

1. **Retrieve,** depending on the strategy:
   - **Passage search** (used by `vector`, `hybrid`, and `adaptive`):
     - `nomic-embed-text` embeds the question.
     - The Neo4j vector index `chunk_embedding` returns the top 50 `Chunk` nodes.
     - The Neo4j full-text index `chunk_text` (BM25) returns the top 50 over the same nodes.
     - The two lists are merged by reciprocal rank fusion (RRF).
   - **Graph search** (used by `hybrid` and `adaptive`):
     - It matches entity names and aliases in the question against the graph.
     - It runs Cypher path templates in Neo4j: up to 3 hops, shortest paths, and paths to the label the question asks for.
     - It collects the `Chunk` nodes listed in the edges' `source_chunk_ids`, and turns the edges into graph facts.
     - If the templates find nothing, an LLM writes a read-only Cypher query (Text2Cypher).
   - **Per strategy:**
     - `vector`: passage search.
     - `hybrid`: both, merged by RRF.
     - `adaptive`: a fixed LangGraph pipeline. An LLM call classifies the question and picks the searches, the app runs them and merges them by RRF, then an LLM call checks whether the top passages are enough. If not, it suggests queries and the pipeline searches again (at most twice); either way the answer step gets the best passages and may reply `NOT_SUPPORTED`.
   - **Rerank:** the reranker (`BAAI/bge-reranker-v2-m3-int8` through FastEmbed, on the CPU) scores the question against up to 50 candidates and keeps the top 8.
2. **Answer:** one LLM call (answer model: `gemma4:12b-mlx`) gets the 8 numbered passages, the graph facts whose passages are among them, and the question. It writes an answer citing [1] to [8], or replies `NOT_SUPPORTED`.
3. **Check:** the app removes citations outside the 8 passages and labels such as `[Graph facts]`, warns about uncited sentences, and maps each [n] to its paper, section, pages, and chunk ID.

## Chat

1. A message arrives at `POST /chat` (the Chat page). On the first message, the API builds the chat agent and starts the MCP server in the same process, on the same Neo4j connection and model clients as the other routes.
2. The chat agent (`chat/agent.py`, a LangGraph graph) runs one turn:

   ```text
   START --> agent --search_papers--> tools --> reply --> END
               |  ^
               |  +--other MCP tools--> tools
               +--no tool call--> END
   ```

   - **`search_papers(question)`** (preferred; runs in the app, not on the MCP server): the LLM rewrites the message into a standalone question from the conversation, and the app runs the `adaptive` strategy on it (Strategies steps 1 to 3). That answer is the turn's reply; the chat LLM never sees the passages.
   - **The 9 MCP tools,** for quick lookups (paper metadata, counts with `run_cypher`, an entity's neighbors, a named passage): the results go back to the LLM, which writes the reply citing `[chunk_id]`.
   - Messages such as greetings or thanks need no tools.
   - The agent keeps no state between turns: each turn gets the earlier turns from `data/chat.json`. The LLM sees the current turn in full, plus earlier turns as question and answer pairs trimmed to about 24,000 tokens.
   - After 6 tool calls in a turn, the app tells it to answer from what it has.
   - On Bedrock, prompt caching lets each call in a turn read the previous call's prompt from cache.
3. For replies the LLM writes, the app checks the answer: `[chunk_id]` citations become [1], [2], and citations to passages that no tool returned are removed with a warning. A reply starting with `NOT_SUPPORTED` is a refusal. Replies from `search_papers` were already checked in Strategies step 3.
4. The API saves the turn to `data/chat.json` (the message, the answer, its citations with passage text, and the trace) and returns it.

## Serve

1. The user runs `serve`. After the preflight checks, it starts the FastAPI service on 127.0.0.1:8000 in the same process (it rejects requests whose Host is not local), then Streamlit on 127.0.0.1:8501. The user opens it in a browser. Every page calls the API over HTTP. Both log to the terminal, tagged `[api]` and `[ui]`. Ctrl-C stops both.
2. **Library page:** each paper's build status and the graph counts (`GET /status`). The UI cannot change the corpus or Neo4j: to add or remove papers, edit `data/corpus/` and run `ingest` from the CLI.
3. **Chat page:** the page loads the saved chat history (`GET /chat`) with tool calls, citations, and traces, and no model calls. Typing a message (`POST /chat`) runs Chat steps 2 to 4 with the MCP server in the same process and saves the turn. **Archive chat history** (`POST /chat/archive`) moves the history to `data/chat_archive_<time>.json`.
4. **Explore page:** type an entity (`/entities/search`, then the neighborhood endpoint), see the graph, and read an edge's evidence (`/chunks/{id}`).
5. **Evaluation page:** pick a run (`/eval/runs`) and read its report.

## Eval

1. The user runs `eval`, optionally with `--strategies`, `--questions`, `--sample`, `--resume <run-id>`, or `--extraction-only` (score only the extracted edges).
2. For each question in `data/eval/questions.jsonl` and each strategy, the app runs Strategies steps 1 to 3. The chat agent is not evaluated; on standalone questions its `search_papers` runs the `adaptive` strategy.
3. **Scoring:**
   - It matches each gold quote to `Chunk` IDs and computes R@5 and MRR on the retrieved passages.
   - An LLM judge (judge model: `qwen3:8b`, a different model from the answer model) scores correctness, faithfulness, and citation accuracy.
   - It records refusals, latency, and tokens.
4. It also scores the extracted edges in Neo4j against `data/eval/gold_edges.jsonl`.
5. It appends each result to `results.jsonl` as soon as it is done, so `--resume` can continue an interrupted run.
6. It prints the summary table and the extraction score, and writes `report.md` and `summary.json` to `data/eval/runs/<id>/`.

## MCP

1. The user adds the server to an MCP client's config, for example `~/.kiro/settings/mcp.json` (Kiro) or Claude Desktop's config:

   ```json
   {
     "mcpServers": {
       "research_agent": {
         "command": "/path/to/miniconda3/envs/research_agent/bin/python",
         "args": ["/path/to/research_agent/research_agent.py", "mcp"]
       }
     }
   }
   ```

2. The client starts `research_agent.py mcp` as a subprocess over stdio (no network port) and lists its tools.
3. The client's model decides which tools to call and writes the answer itself; the server never answers. Every tool is read-only and returns JSON. The logic lives in `retrieval/corpus.py`; `mcp_server.py` only registers it.
   - `search_passages(query, k)`: Strategies step 1's passage search (Neo4j vector index + full-text BM25, merged by RRF), then the reranker, if one is configured, to `k` (max 20).
   - `search_graph(question, k)`: Strategies step 1's graph search with path templates only, then rerank. If the question names no entity in the graph, it returns nothing with a note; there is no Text2Cypher inside the server.
   - `graph_schema()`: relationship patterns read from Neo4j, plus properties and Cypher rules, for the client to write its own query.
   - `run_cypher(cypher)`: one read-only query written by the client's model. It must be a single statement starting with `MATCH` or `WITH`, write and admin keywords are rejected, `LIMIT 50` is added if missing, and it runs in a read-only Neo4j session with a 5 s timeout.
   - `get_passage(chunk_id, context)`: the passage, and with `context=1` the passages before and after it (NEXT links).
   - `list_papers()` and `get_paper(paper_id)`: paper metadata, authors, section titles, and in-corpus citations (CITES).
   - `find_entity(name)` and `get_neighborhood(entity_id, label, hops)`: entity lookup and its edges with evidence chunk IDs. The tool description warns that results are large: about 3k to 13k tokens at `hops=1` and 30k to 50k at `hops=2`, because shared datasets and baselines connect to most papers.
4. The reranker is the only model call in the server; the other tools read Neo4j only.

## Browsing the Graph

Open <http://127.0.0.1:7474> (user `neo4j`, password from `.env`):

```cypher
MATCH (a:Paper)-[c:CITES]->(b:Paper) RETURN a.title, b.title
```

## Tests

```bash
pytest
```
