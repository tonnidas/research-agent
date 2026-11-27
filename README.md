# research_agent

A prototype GraphRAG research assistant for a folder of research papers. It
builds a knowledge graph and a vector index from the PDFs, then answers
questions that span many papers. Every answer cites the passages it used, or
says the papers do not support an answer.

## How It Works

```text
data/corpus/*.pdf --> parse --> chunk --> embed --> extract --> resolve --> Neo4j
                                                                            |
question --> retrieve (vector + keyword + graph) --> rerank <---------------+
         --> answer with citations, or a refusal
```

## Project Layout

```text
research_agent/
├── research_agent.py      # CLI entry point
├── config.yaml            # models, retrieval, and Neo4j settings
├── .env                   # NEO4J_PASSWORD and API keys (not in git)
├── docker-compose.yml     # Neo4j
├── FLOW.md              # step-by-step flow of every command
├── src/research_agent/
│   ├── cli.py             # every command
│   ├── pipeline/          # parse, chunk, embed, metadata, extract, resolve
│   ├── retrieval/         # passage search, graph retrieval, fusion, citations
│   ├── answer.py          # answer generation and citation checks
│   ├── agent_pipeline.py  # agent_pipeline strategy: fixed LangGraph pipeline
│   ├── agent_tools.py     # agent_tools: tool-calling chat agent over MCP
│   ├── chat.py            # chat session
│   ├── eval/              # benchmark and report
│   ├── api/               # FastAPI service
│   ├── tools.py           # corpus search and read functions (the MCP tools)
│   ├── mcp_server.py      # MCP server (stdio) over tools.py
│   └── ui/                # Streamlit and Gradio apps
├── tests/
└── data/                  # everything local (not in git)
    ├── corpus/            # your PDFs
    ├── cache/             # parsed text, chunks, metadata, extractions
    ├── neo4j/             # database files
    ├── eval/              # questions, gold edges, runs
    └── sessions/          # saved chats
```

## Setup

1. Create the conda environment and install the package:

   ```bash
   conda env create -f environment.yml   # first time only
   conda activate research_agent
   pip install -e ".[dev]"
   ```

2. Pull the embedding model (and `gemma4:12b-mlx` if `config.yaml` uses
   Ollama for chat):

   ```bash
   ollama pull nomic-embed-text
   ```

3. Create `.env` in the repo root. Set the Neo4j password (at least 8
   characters) before step 4: Neo4j stores it on first start, and changing it
   later has no effect. Add API keys only for hosted providers that
   `config.yaml` uses.

   ```bash
   NEO4J_PASSWORD=<at least 8 characters>
   # ANTHROPIC_API_KEY=...
   # OPENAI_API_KEY=...
   # GROQ_API_KEY=...
   ```

   Run `chmod 600 .env` so only you can read it.

4. Review `config.yaml`: the models per role, the retrieval settings, and
   the Bedrock region. It uses Amazon Bedrock (Claude Haiku answers, Claude
   Sonnet judges, Cohere Rerank in `us-west-2`), which needs AWS credentials.
   To run fully local, set each model to `provider: ollama` and remove the
   reranker. Every setting is listed in [FLOW.md](FLOW.md#setup-once).

5. Create the data folder (`data/` is not in git) and start Neo4j
   (published on `127.0.0.1` only, data in `data/neo4j/`):

   ```bash
   mkdir -p data/corpus
   docker compose up -d
   ```

There is no separate check command. Every command first checks that
`data/` and `config.yaml` exist, Neo4j is reachable with the password,
Ollama has the models, API keys are set, and the vector index matches the
embedding model. It prints one `Checks: ...` line, or a table with how to fix
each failure and stops. Details: [FLOW.md](FLOW.md#preflight).

## Run

Put PDFs in `data/corpus/`, then:

```bash
python research_agent.py init                  # build the graph and index
python research_agent.py ask "How do GRACE and GCA generate graph views?"
python research_agent.py chat                  # chat with the agent, /help for commands
```

| Command | What it does |
|---|---|
| `init` | Build or resume the pipeline for `data/corpus/`. |
| `sync` | Apply added, changed, or removed PDFs. |
| `status` | Per-paper build status and counts. |
| `ask "<question>"` | One answer; `--strategy`, `--json`, `--trace`. |
| `chat` | Multi-turn chat; the agent calls the MCP tools as needed. |
| `explore "<entity>"` | An entity's neighbors; `--html` for a graph view. |
| `eval` | Run the benchmark in `data/eval/` and write a report. |
| `serve` | Local API on `127.0.0.1:8000`. |
| `ui` | Streamlit app, or `--app gradio` for the chat demo. |
| `mcp` | MCP server over stdio, for MCP clients. |

### Web UI

In two terminals:

```bash
python research_agent.py serve             # API, docs at http://127.0.0.1:8000/docs
python research_agent.py ui                # http://127.0.0.1:8501
```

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
| `get_neighborhood(entity_id, label, hops)` | Nodes and edges with evidence chunk IDs |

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

Step-by-step flow of every command: [FLOW.md](FLOW.md). Design details:
[spec.md](spec.md).

## Tests

```bash
pytest
```
