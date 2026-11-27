# User and Logic Flow

What happens, step by step, for each command. Paths are relative to the repo
root. Models are the ones in the current `config.yaml`.

## Setup (once)

1. The user creates `.env` in the repo root with `NEO4J_PASSWORD` (and API
   keys for any hosted provider).
2. The user updates `config.yaml` in the repo root to choose the models and
   settings:
   - **Models per role** (`models:`), each with `provider` (`ollama`,
     `bedrock`, `groq`, `anthropic`, or `openai`), `model`, and optional
     `max_tokens` and `reasoning`:
     - `answer`: writes the cited answer.
     - `agent`: classifies, checks evidence, rewrites follow-ups, and writes
       Text2Cypher.
     - `extractor`: extracts entities and relationships during init, and
       confirms entity merges.
     - `judge`: scores answers in eval; best a different model from
       `answer`.
     - `embeddings`: `ollama` or `openai` only; changing it means
       re-embedding with `init --stage embed`.
   - **Provider settings:** `bedrock.region` and `bedrock.profile` (empty for
     the default AWS credentials), `ollama.base_url`, and the `api_key_env`
     names for Anthropic, OpenAI, and Groq.
   - **Retrieval:** `top_k` (passages sent to the answer model), `keyword`
     (BM25 on or off), `reranker` (a Bedrock rerank model, or remove it), and
     `candidates` (passages gathered before reranking).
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

## Preflight

Runs at the start of `init`, `sync`, `chat`, `explore`, `eval`, `serve`,
and `mcp` (not `status` or `ui`), before any other work.

1. **Data:** `data/` must exist. If not, the check fails with
   "Create it and add PDFs: `mkdir -p data/corpus`".
2. **Config:** `config.yaml` must exist in the repo root; the check lists the
   providers it uses. A missing file fails with "Restore it with
   `git checkout config.yaml`". Invalid YAML or settings stop the command
   with a config error before the checks.
3. **Neo4j:** `NEO4J_PASSWORD` must be set (from `.env`), the login must work,
   and the version must be 5.11 or later (native vector indexes).
4. **Ollama:** only if a role uses Ollama. The server must be reachable and
   every Ollama model in the config pulled.
5. **API keys:** for each key-based provider the config uses (Anthropic,
   OpenAI, Groq), its environment variable must be set. Bedrock uses AWS
   credentials and is not checked here; an expired token shows up on the
   first Bedrock call.
6. **Embedding index:** the Neo4j vector index must have been built with the
   configured embedding model and dimension (skipped before the first build).
   `init --stage embed` and `init --rebuild` ignore a mismatch, since they
   re-embed.
7. **All pass:** the app prints one line, for example `Checks: Data ok,
   Config ok, Neo4j ok, Ollama ok, Model nomic-embed-text ok, Embedding index
   ok`, and creates any missing subfolders of `data/`:
   - `data/corpus/`
   - `data/cache/parsed/`, `data/cache/chunks/`, `data/cache/metadata/`,
     `data/cache/extraction/`
   - `data/eval/runs/`
   - `data/sessions/`

   (`data/neo4j/` is created by `docker compose up -d`.)
8. **Any fail:** the app prints every check in a table, then "How to fix" for
   each failure, and exits with code 1 without doing anything else.

`mcp` prints the checks to stderr, because stdout carries the MCP protocol.
`GET /health` in the API runs the same service checks.

## Init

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

## Sync

1. The user adds, replaces, or deletes PDFs in `data/corpus/` and runs `sync`.
2. For each deleted file, the app removes the paper from Neo4j: its `Paper`
   node, its `Chunk` nodes and their index entries, its share of
   `source_chunk_ids` on edges, and any entities, researchers, and
   institutions left orphaned. It also deletes the paper's cache files and
   manifest entry.
3. It runs the same steps as Init, rebuilding only new or changed files (by
   content hash).
4. It prints the same report, plus the list of removed files.

## Strategies (eval)

`eval` compares four strategies on the same questions: `vector`, `graph`,
`hybrid`, and `agent_pipeline`. Each runs the steps below. The chat agent's
`search_papers` tool runs the `agent_pipeline` strategy (Chat step 3).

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
     - `agent_pipeline`: a fixed LangGraph pipeline. An LLM call classifies the question and
       picks the searches, the app runs them and merges them by RRF, then an
       LLM call checks whether the top passages are enough. If not, it
       suggests queries and the agent searches again (at most twice) or
       refuses.
   - **Rerank:** Cohere Rerank 3.5 on Bedrock scores the question against up
     to 50 candidates and keeps the top 8.
2. **Answer:** one LLM call (answer model: Claude Haiku) gets the 8 numbered
   passages, the graph facts whose passages are among them, and the question.
   It writes an answer citing [1] to [8], or replies `NOT_SUPPORTED`.
3. **Check:** the app removes citations outside the 8 passages and labels such
   as `[Graph facts]`, warns about uncited sentences, and maps each [n] to its
   paper, section, pages, and chunk ID.

## Chat

1. The user runs `chat`. The app connects to Neo4j, builds the model clients,
   starts the MCP server (`research_agent.py mcp`) as a subprocess over
   stdio, and shows a `>` prompt.
2. The user types a message.
3. The `agent_tools` LangGraph agent runs one turn:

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
   - The LLM sees the current turn in full, plus earlier turns as question
     and answer pairs trimmed to about 24,000 tokens.
   - After 6 tool calls in a turn, the app tells it to answer from what it
     has.
   - On Bedrock, prompt caching lets each call in a turn read the previous
     call's prompt from cache.
4. For replies the LLM writes, the app checks the answer: `[chunk_id]`
   citations become [1], [2], and citations to passages that no tool
   returned are removed with a warning. A reply starting with
   `NOT_SUPPORTED` is a refusal. Replies from `search_papers` were already
   checked in Strategies step 3.
5. The app prints one line per tool call, for example
   `- search_papers(question='Which datasets does BGRL evaluate on?')`, then
   the answer and sources, and goes back to step 2.
6. At any prompt the user can type:
   - `/why`: the last trace (tool calls, tokens, cache reads and writes).
   - `/sources`: the full text of the cited passages.
   - `/new`: save and start a fresh session.
   - `/save`: save the session.
   - `/help`: list commands.
7. On `/exit` or Ctrl-D, the app saves the session as JSON to
   `data/sessions/` and quits.

## Explore

1. The user runs `explore "<entity>"`, optionally with `--hops 1-3` or
   `--html <file>`.
2. The app looks the entity up by name or alias in the Neo4j entity catalog,
   or suggests close matches.
3. It reads the neighborhood from Neo4j and prints neighbors grouped by
   relationship type, with a snippet from each edge's supporting `Chunk`.
4. With `--html`, it writes an interactive pyvis graph file.

## Eval

1. The user runs `eval`, optionally with `--strategies`, `--sample`, or
   `--resume <run-id>`.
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

## Web UI

1. The user runs `serve` in one terminal: the FastAPI service starts on
   127.0.0.1:8000 and rejects requests whose Host or Origin is not local.
2. The user runs `ui` in another: Streamlit starts on 127.0.0.1:8501. The user
   opens it in a browser. Every page calls the API over HTTP.
3. **Library page:** upload PDFs (`POST /documents` writes to
   `data/corpus/`), click Sync (`POST /sync` runs the Sync steps as a
   background job), and click Refresh (`GET /jobs/{id}`) until it is done.
4. **Chat page:** type a message (`POST /chat`; later turns send the
   `session_id` from the first reply). The API runs Chat steps 3 and 4 with
   the MCP server in the same process. Sessions last until the API stops.
   The page shows the tool calls, the answer, citations, and the trace.
5. **Explore page:** type an entity (`/entities/search`, then the
   neighborhood endpoint), see the graph, and read an edge's evidence
   (`/chunks/{id}`).
6. **Evaluation page:** pick a run (`/eval/runs`) and see its tables and
   report.
7. `ui --app gradio` instead opens a single chat page on 127.0.0.1:7860 that
   uses `POST /chat` the same way.

## MCP

1. The user adds the server to an MCP client's config (Kiro, Claude Desktop).
2. The client starts `research_agent.py mcp` as a subprocess over stdio (no
   network port) and lists its tools.
3. The client's model decides which tools to call and writes the answer
   itself; the server never answers. Every tool is read-only and returns JSON.
   The logic lives in `src/research_agent/tools.py`; `mcp_server.py` only
   registers it.
   - `search_passages(query, k)`: Strategies step 1's passage search (Neo4j vector
     index + full-text BM25, merged by RRF), then Cohere rerank to `k`
     (max 20).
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
