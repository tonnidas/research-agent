# research_agent

A prototype GraphRAG research assistant for a folder of research papers. It
builds a knowledge graph and a vector index from the PDFs, then answers
questions that span many papers. Every answer cites the passages it used, or
says the papers do not support an answer.

## How It Works

```text
data/corpus/*.pdf --> parse --> chunk --> embed --> extract --> resolve --> Neo4j
                                                                            |
message --> chat agent --search_papers--> agent_pipeline retrieval <--------+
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
│   ├── pipeline/          # parse, chunk, embed, metadata, extract, resolve
│   ├── retrieval/         # passage search, graph retrieval, fusion, agent_pipeline, LightRAG
│   ├── answer.py          # answer generation and citation checks
│   ├── agent_tools.py     # chat agent: search_papers plus the MCP tools
│   ├── chat.py            # chat history (data/chat.json)
│   ├── eval/              # benchmark and report
│   ├── api/               # FastAPI service
│   ├── tools.py           # corpus search and read functions (the MCP tools)
│   ├── mcp_server.py      # MCP server (stdio) over tools.py
│   └── ui/                # Streamlit app and Gradio graph explorer
├── tests/
└── data/                  # everything local (not in git)
    ├── corpus/            # your PDFs
    ├── cache/             # parsed text, chunks, metadata, extractions
    ├── neo4j/             # database files
    ├── eval/              # questions, gold edges, runs
    ├── lightrag/          # LightRAG baseline index (init --lightrag)
    └── chat.json          # the chat history (web UI)
```

## Setup

1. Create the conda environment and install the package:

   ```bash
   conda env create -f environment.yml   # first time only
   conda activate research_agent
   pip install -e ".[dev,bedrock]"       # bedrock: the committed config.yaml uses it
   pip install -e ".[lightrag]"          # optional: the LightRAG baseline for eval
   ```

2. Pull the embedding model (and `gemma4:12b-mlx` if `config.yaml` uses
   Ollama for chat):

   ```bash
   ollama pull nomic-embed-text
   ```

3. Create `.env` in the repo root. Set the Neo4j password (at least 8
   characters) before step 4: Neo4j stores it on first start, and changing it
   later has no effect. Add the API key a provider in `config.yaml` needs,
   under its usual name.

   ```bash
   NEO4J_PASSWORD=<at least 8 characters>
   # OPENAI_API_KEY=...  (only for providers that read an API key)
   ```

   Run `chmod 600 .env` so only you can read it.

4. Review `config.yaml`. Each model role names a LangChain provider
   (`bedrock_converse`, `ollama`, `openai`, `anthropic`, `groq`,
   `google_genai`, ...), a model, and `params` for that provider. Install the
   provider's package (`pip install langchain-<provider>`). The committed
   config uses Amazon Bedrock in `us-west-2` (Claude Haiku answers, Claude
   Sonnet judges, Cohere Rerank), which needs AWS credentials. To run fully
   local, use `provider: ollama` for every role (with `num_predict` instead
   of `max_tokens`) and remove the reranker. Every setting is listed in
   [Flow](#setup-once).

5. Create the data folder (`data/` is not in git) and start Neo4j
   (published on `127.0.0.1` only, data in `data/neo4j/`):

   ```bash
   mkdir -p data/corpus
   docker compose up -d
   ```

There is no separate check command. Every command except `status` first
checks that
`data/` and `config.yaml` exist, Neo4j is reachable with the password,
every model client can be built, Ollama has the models, and the vector
index matches the embedding model. It prints one `Checks: ...` line, or a table with how to fix
each failure and stops. Details: [Flow](#preflight).

## Run

Put PDFs in `data/corpus/`, then:

```bash
python research_agent.py init                  # build the graph and index
python research_agent.py serve                 # API and web UI: http://127.0.0.1:8501
```

| Command | What it does |
|---|---|
| `init` | Build or resume the pipeline for `data/corpus/`; `--lightrag` also builds the LightRAG baseline for eval. |
| `sync` | Apply added, changed, or removed PDFs. |
| `status` | Per-paper build status and counts. |
| `eval` | Run the benchmark in `data/eval/` and write a report. |
| `serve` | Local API and web UI; `--ui gradio` or `--ui none` (API only). |
| `mcp` | MCP server over stdio, for MCP clients. |

### Web UI

```bash
python research_agent.py serve               # http://127.0.0.1:8501
```

`serve` starts the API on `127.0.0.1:8000` (docs at `/docs`) and the
Streamlit app (Library, Chat, Explore, Evaluation); Ctrl-C stops both.
`--ui gradio` opens the Gradio graph explorer on port 7860 instead;
`--ui none` starts the API alone.

### MCP Server

`python research_agent.py mcp` serves read-only tools for searching and reading
the corpus over stdio. It does not answer questions; the calling model does.
The MCP client starts it; it opens no network port.

| Tool | Returns |
|---|---|
| `search_passages(query, k)` | Passages by vector + BM25 search, reranked |
| `search_graph(question, k)` | Linked entities, graph paths, facts, and their passages |
| `graph_schema()` | Node labels, relationship patterns, and properties |
| `run_cypher(cypher)` | Rows of one read-only Cypher query (max 50, 5 s timeout) |
| `get_passage(chunk_id, context)` | A passage, optionally with its neighbors |
| `list_papers()` | Every paper with title, year, venue, and authors |
| `get_paper(paper_id)` | Metadata, sections, and in-corpus citations |
| `find_entity(name)` | An entity by name or alias, plus close matches |
| `get_neighborhood(entity_id, label, hops)` | Nodes and edges with evidence (hops=2: 30k to 50k tokens) |

For example, in `~/.kiro/settings/mcp.json` (or Claude Desktop's config):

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

### Browsing the Graph

Open <http://127.0.0.1:7474> (user `neo4j`, password from `.env`):

```cypher
MATCH (a:Paper)-[c:CITES]->(b:Paper) RETURN a.title, b.title
```

Step-by-step flow of every command: [Flow](#flow).

## Tests

```bash
pytest
```

## Flow

What happens, step by step, for each command. Paths are relative to the repo
root. Models are the ones in the current `config.yaml`.

### Setup (once)

1. The user creates `.env` in the repo root with `NEO4J_PASSWORD` (and the
   API key any provider in `config.yaml` needs).
2. The user updates `config.yaml` in the repo root to choose the models and
   settings:
   - **Models per role** (`models:`), each with `provider` (a LangChain
     provider name for `init_chat_model`, or for `init_embeddings` in the
     `embeddings` role), `model`, and `params` (passed as-is to the
     provider's model class, for example `region_name` and `max_tokens` for
     Bedrock, or `num_predict` and `reasoning` for Ollama):
     - `answer`: writes the cited answer.
     - `agent`: the chat agent (tool calls, and the standalone question for
       `search_papers`), plus `agent_pipeline`'s classify and evidence-check
       calls and Text2Cypher.
     - `extractor`: extracts entities and relationships during init, and
       confirms entity merges.
     - `judge`: scores answers in eval; best a different model from
       `answer`.
     - `embeddings`: any provider `init_embeddings` supports; changing it
       means re-embedding with `init --stage embed`.
   - **Retrieval:** `top_k` (passages sent to the answer model), `keyword`
     (BM25 on or off), `reranker` (a Bedrock rerank model with its `region`,
     or remove it), and `candidates` (passages gathered before reranking).
   - **Build:** `chunking` (passage size and overlap), `extraction` (on or
     off, and which section kinds), `resolution` (on or off, similarity
     threshold, LLM confirmation), and `metadata` (OpenAlex on or off).
   - **Neo4j:** `uri`, `user`, `database`, and `password_env` (the `.env`
     variable that holds the password).

   Changing a chat model keeps all existing work: only new LLM calls use it.
3. The user pulls the Ollama models the config uses, for example
   `ollama pull nomic-embed-text`.
4. The user creates `data/corpus/` (`mkdir -p data/corpus`). `data/` is
   git-ignored, so a fresh clone does not have it.
5. The user runs `docker compose up -d`. Neo4j 5.26 Community starts as
   container `research-agent-neo4j` on 127.0.0.1 (7474 console, 7687 Bolt),
   with its files in `data/neo4j/`.
6. There is no separate check command: every command runs the preflight
   checks (see Preflight) first.

### Preflight

Runs at the start of `init`, `sync`, `eval`, `serve`, and `mcp` (not
`status`), before any other work.

1. **Data:** `data/` must exist. If not, the check fails with
   "Create it and add PDFs: `mkdir -p data/corpus`".
2. **Config:** `config.yaml` must exist in the repo root; the check lists the
   providers it uses. A missing file fails with "Restore it with
   `git checkout config.yaml`". Invalid YAML or settings stop the command
   with a config error before the checks.
3. **Neo4j:** `NEO4J_PASSWORD` must be set (from `.env`), the login must work,
   and the version must be 5.11 or later (native vector indexes).
4. **Models:** every role's model client is built, without a model call. An
   unknown provider, a missing provider package, or a missing API key fails
   here. An expired AWS token shows up only on the first Bedrock call.
5. **Ollama:** only if a role uses Ollama. The server must be reachable
   (`params.base_url`, default `http://127.0.0.1:11434`) and every Ollama
   model in the config pulled.
6. **Embedding index:** the Neo4j vector index must have been built with the
   configured embedding model and dimension (skipped before the first build).
   `init --stage embed` and `init --rebuild` ignore a mismatch, since they
   re-embed.
7. **All pass:** the app prints one line, for example `Checks: Data ok,
   Config ok, Neo4j ok, Models ok, Ollama ok, Model nomic-embed-text ok,
   Embedding index ok`, and creates any missing subfolders of `data/`:
   - `data/corpus/`
   - `data/cache/parsed/`, `data/cache/chunks/`, `data/cache/metadata/`,
     `data/cache/extraction/`
   - `data/eval/runs/`

   (`data/neo4j/` is created by `docker compose up -d`.)
8. **Any fail:** the app prints every check in a table, then "How to fix" for
   each failure, and exits with code 1 without doing anything else.

`mcp` prints the checks to stderr, because stdout carries the MCP protocol.
`GET /health` in the API runs the same service checks.

### Init

1. The user puts PDFs in `data/corpus/` and runs `init`.
2. The app loads `config.yaml` and `.env` and runs the preflight checks
   (see Preflight). It does not create `config.yaml` or `data/`.
3. For each PDF, it compares fingerprints in `data/manifest.json` and skips
   stages that are already done.
4. **Parse:** PyMuPDF reads the text and splits it into sections (abstract,
   method, experiments, and so on) into `data/cache/parsed/`.
5. **Chunk:** it cuts sections into passages of about 400 tokens with 50 tokens
   of overlap, inside section boundaries, into `data/cache/chunks/`.
6. **Embed:**
   - `nomic-embed-text`, running locally in Ollama, turns each passage into a
     768-dimension vector.
   - The app writes each passage to Neo4j as a `Chunk` node (text, section,
     pages, vector), linked to its `Paper` node and to the next chunk.
   - Neo4j's built-in vector index `chunk_embedding` (cosine) and full-text
     index `chunk_text` (BM25, `english` analyzer) cover these nodes. There is
     no separate vector store such as FAISS or ChromaDB.
7. **Metadata:** it looks up each paper on OpenAlex and writes `Researcher`
   and `Institution` nodes with `AUTHORED`, `AFFILIATED_WITH`, and `CITES`
   edges; responses are cached in `data/cache/metadata/`.
8. **Extract:**
   - One LLM call per passage (extractor model: Claude Haiku on Bedrock,
     structured JSON) lists Methods, Datasets, Problems, and Concepts and the
     relationships between them: PROPOSES, EVALUATED_ON, COMPARES_WITH,
     ADDRESSES, EXTENDS, and USES.
   - The app drops entities not found in the text and relationships of the
     wrong type.
   - Results are cached per passage, with the model that produced them, in
     `data/cache/extraction/`.
9. **Resolve** (once over all papers):
   - It merges duplicate names: rules first (variants, abbreviations), then
     embedding similarity confirmed by an LLM call. Decisions are cached in
     `data/cache/resolution.json`.
   - It writes entity nodes and relationship edges to Neo4j. Each edge stores
     `source_chunk_ids`, the passages that state it.
10. It prints a table of stages run or skipped, plus the graph counts.
11. **LightRAG** (optional, `init --lightrag`, needs the `lightrag` extra):
    it indexes every chunk LightRAG does not have yet into `data/lightrag/`,
    for `eval --strategies lightrag`. LightRAG extracts its own entity graph
    with the extractor model, about two LLM calls per chunk (`MAX_GLEANING=0`
    halves that), and a rerun continues where it stopped.

### Sync

1. The user adds, replaces, or deletes PDFs in `data/corpus/` and runs `sync`.
2. For each deleted file, the app removes the paper from Neo4j: its `Paper`
   node, its `Chunk` nodes and their index entries, its share of
   `source_chunk_ids` on edges, and any entities, researchers, and
   institutions left orphaned. It also deletes the paper's cache files and
   manifest entry.
3. It runs the same steps as Init, rebuilding only new or changed files (by
   content hash).
4. It prints the same report, plus the list of removed files.

### Strategies (eval)

`eval` compares five strategies on the same questions: `vector`, `graph`,
`hybrid`, `agent_pipeline`, and `lightrag`. Each runs the steps below. The
chat agent's `search_papers` tool runs the `agent_pipeline` strategy (Chat
step 2).

1. **Retrieve,** depending on the strategy:
   - **Passage search** (used by `vector`, `hybrid`, and `agent_pipeline`):
     - `nomic-embed-text` embeds the question.
     - The Neo4j vector index `chunk_embedding` returns the top 50 `Chunk`
       nodes.
     - The Neo4j full-text index `chunk_text` (BM25) returns the top 50 over
       the same nodes.
     - The two lists are merged by reciprocal rank fusion (RRF).
   - **Graph search** (used by `graph`, `hybrid`, and `agent_pipeline`):
     - It matches entity names and aliases in the question against the graph.
     - It runs Cypher path templates in Neo4j: up to 3 hops, shortest paths,
       and paths to the label the question asks for.
     - It collects the `Chunk` nodes listed in the edges'
       `source_chunk_ids`, and turns the edges into graph facts.
     - If the templates find nothing, an LLM writes a read-only Cypher query
       (Text2Cypher).
   - **Per strategy:**
     - `vector`: passage search.
     - `graph`: graph search.
     - `hybrid`: both, merged by RRF.
     - `agent_pipeline`: a fixed LangGraph pipeline. An LLM call classifies
       the question and picks the searches, the app runs them and merges
       them by RRF, then an LLM call checks whether the top passages are
       enough. If not, it suggests queries and the pipeline searches again
       (at most twice) or refuses.
     - `lightrag`: the LightRAG baseline (HKUDS `lightrag-hku`), indexed by
       Init step 11. Each of our chunks is one LightRAG document, so its
       results map back to our chunks. It retrieves in LightRAG's `mix` mode
       (its graph plus vector search, no reranking); steps 2 and 3 are the
       same as for the other strategies.
   - **Rerank:** Cohere Rerank 3.5 on Bedrock scores the question against up
     to 50 candidates and keeps the top 8.
2. **Answer:** one LLM call (answer model: Claude Haiku) gets the 8 numbered
   passages, the graph facts whose passages are among them, and the question.
   It writes an answer citing [1] to [8], or replies `NOT_SUPPORTED`.
3. **Check:** the app removes citations outside the 8 passages and labels such
   as `[Graph facts]`, warns about uncited sentences, and maps each [n] to its
   paper, section, pages, and chunk ID.

### Chat

1. A message arrives at `POST /chat` (the Chat page). On the first message,
   the API connects to Neo4j, builds the model clients, and starts the MCP
   server in the same process.
2. The `agent_tools` LangGraph agent runs one turn:

   ```text
   START --> agent --search_papers--> tools --> reply --> END
               |  ^
               |  +--other MCP tools--> tools
               +--no tool call--> END
   ```

   - **`search_papers(question)`** (preferred; runs in the app, not on the
     MCP server): the LLM rewrites the message into a standalone question
     from the conversation, and the app runs the `agent_pipeline` strategy
     on it (Strategies steps 1 to 3). That answer is the turn's reply; the
     chat LLM never sees the passages.
   - **The 9 MCP tools,** for quick lookups (paper metadata, counts with
     `run_cypher`, an entity's neighbors, a named passage): the results go
     back to the LLM, which writes the reply citing `[chunk_id]`.
   - Messages such as greetings or thanks need no tools.
   - The agent keeps no state between turns: each turn gets the earlier
     turns from `data/chat.json`. The LLM sees the current turn in full, plus
     earlier turns as question and answer pairs trimmed to about 24,000
     tokens.
   - After 6 tool calls in a turn, the app tells it to answer from what it
     has.
   - On Bedrock, prompt caching lets each call in a turn read the previous
     call's prompt from cache.
3. For replies the LLM writes, the app checks the answer: `[chunk_id]`
   citations become [1], [2], and citations to passages that no tool
   returned are removed with a warning. A reply starting with
   `NOT_SUPPORTED` is a refusal. Replies from `search_papers` were already
   checked in Strategies step 3.
4. The API saves the turn to `data/chat.json` (the message, the answer, its
   citations with passage text, and the trace) and returns it.

### Eval

1. The user runs `eval`, optionally with `--strategies`, `--sample`, or
   `--resume <run-id>`. `--strategies lightrag` needs `init --lightrag`
   first.
2. For each question in `data/eval/questions.jsonl` and each strategy, the app
   runs Strategies steps 1 to 3. The chat agent is not evaluated; on
   standalone questions its `search_papers` runs `agent_pipeline`.
3. **Scoring:**
   - It matches each gold quote to `Chunk` IDs and computes R@5 and MRR on the
     retrieved passages.
   - An LLM judge (judge model: Claude Sonnet) scores correctness,
     faithfulness, and citation accuracy.
   - It records refusals, latency, and tokens.
4. It also scores the extracted edges in Neo4j against
   `data/eval/gold_edges.jsonl`.
5. It appends each result to `results.jsonl` as soon as it is done, so
   `--resume` can continue an interrupted run.
6. It prints the summary table and writes `report.md` and `summary.json` to
   `data/eval/runs/<id>/`.

### Serve

1. The user runs `serve`. After the preflight checks, it starts the FastAPI
   service on 127.0.0.1:8000 in the same process (it rejects requests whose
   Host or Origin is not local), then Streamlit on 127.0.0.1:8501. The user
   opens it in a browser. Every page calls the API over HTTP. Ctrl-C stops
   both. `--ui none` starts the API alone.
2. **Library page:** upload PDFs (`POST /documents` writes to
   `data/corpus/`), click Sync (`POST /sync` runs the Sync steps as a
   background job), and click Refresh (`GET /jobs/{id}`) until it is done.
3. **Chat page:** the page loads the saved chat history (`GET /chat`), the
   same one the CLI uses, with tool calls, citations, and traces, and no
   model calls. Typing a message (`POST /chat`) runs Chat steps 2 to 4
   with the MCP server in the same process and saves the turn. **Archive
   chat history** (`POST /chat/archive`) moves the history to
   `data/chat_archive_<time>.json`.
4. **Explore page:** type an entity (`/entities/search`, then the
   neighborhood endpoint), see the graph, and read an edge's evidence
   (`/chunks/{id}`).
5. **Evaluation page:** pick a run (`/eval/runs`) and see its tables and
   report.
6. `serve --ui gradio` instead opens a graph explorer on 127.0.0.1:7860:
   type an entity and the hops, see the graph, and pick an edge to read its
   evidence (the same API calls as the Explore page).

### MCP

1. The user adds the server to an MCP client's config (Kiro, Claude Desktop).
2. The client starts `research_agent.py mcp` as a subprocess over stdio (no
   network port) and lists its tools.
3. The client's model decides which tools to call and writes the answer
   itself; the server never answers. Every tool is read-only and returns JSON.
   The logic lives in `src/research_agent/tools.py`; `mcp_server.py` only
   registers it.
   - `search_passages(query, k)`: Strategies step 1's passage search (Neo4j
     vector index + full-text BM25, merged by RRF), then Cohere rerank to
     `k` (max 20).
   - `search_graph(question, k)`: Strategies step 1's graph search with path
     templates only, then rerank. If the question names no entity in the
     graph, it returns nothing with a note; there is no Text2Cypher inside the
     server.
   - `graph_schema()`: relationship patterns read from Neo4j, plus properties
     and Cypher rules, for the client to write its own query.
   - `run_cypher(cypher)`: one read-only query written by the client's model.
     It must be a single statement starting with `MATCH` or `WITH`, write and
     admin keywords are rejected, `LIMIT 50` is added if missing, and it runs
     in a read-only Neo4j session with a 5 s timeout.
   - `get_passage(chunk_id, context)`: the passage, and with `context=1` the
     passages before and after it (NEXT links).
   - `list_papers()` and `get_paper(paper_id)`: paper metadata, authors,
     section titles, and in-corpus citations (CITES).
   - `find_entity(name)` and `get_neighborhood(entity_id, label, hops)`:
     entity lookup and its edges with evidence chunk IDs. The tool
     description warns that results are large: about 3k to 13k tokens at
     `hops=1` and 30k to 50k at `hops=2`, because shared datasets and
     baselines connect to most papers.
4. The reranker is the only model call in the server; the other tools read
   Neo4j only.
