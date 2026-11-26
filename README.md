# research_agent

An agentic GraphRAG research assistant for a folder of research papers. It
builds a knowledge graph and a vector index from the PDFs, then answers
questions that span many papers. Every answer cites the passages it used and
shows the graph path behind it, or says the corpus does not support an
answer.

**Status:** in development. Working so far (M0 to M10 in [spec.md](spec.md)):
`doctor`; `init` and `status` for every build stage (parse, chunk, embed,
metadata, extract, resolve); `ask` with vector, graph, hybrid, or agent
(`auto`) retrieval and cited answers; `chat` with follow-up rewriting and
slash commands; `explore` with an HTML graph view; and `eval` for the four
strategies and for extraction quality. Other commands and strategies print
which milestone adds them.

## How It Works

```text
corpus/*.pdf --> parse --> chunk --> embed --> extract --> resolve --> Neo4j
                                                                       |
question --> LangGraph agent --> vector + graph retrieval <-----------+
         --> answer with citations and graph path, or a refusal
```

- **Graph and vectors:** Neo4j stores entities, relationships, provenance,
  and chunk embeddings.
- **Retrieval:** vector plus keyword (BM25) search, with an optional reranker
  (Bedrock Cohere Rerank).
- **Models:** local models through Ollama by default; Anthropic, OpenAI,
  Groq, and Amazon Bedrock can be configured per role.
- **Interfaces:** a CLI, a local FastAPI service, and Streamlit and Gradio
  front ends.
- **Evaluation:** a benchmark comparing vector, graph, hybrid, and agent
  retrieval.

## Requirements

- [Conda](https://docs.conda.io/) (Miniconda is enough); the project uses
  the `research_agent` environment with Python 3.11
- Docker Desktop (for Neo4j)
- [Ollama](https://ollama.com/) with `gemma4:12b-mlx` and `nomic-embed-text`

## Setup

1. Create or update the conda environment and install the package:

   ```bash
   conda env create -f environment.yml   # first time only
   conda activate research_agent
   pip install -e ".[dev]"
   ```

2. Pull the local models:

   ```bash
   ollama pull gemma4:12b-mlx
   ollama pull nomic-embed-text
   ```

3. Create a work directory with your PDFs:

   ```text
   my_research/
   └── corpus/
       ├── paper1.pdf
       └── paper2.pdf
   ```

4. Create `.env` in the work directory with a Neo4j password of at least 8
   characters. Neo4j stores it on first start, so set it before step 5:

   ```bash
   cd my_research
   echo "NEO4J_PASSWORD=$(openssl rand -base64 24)" > .env && chmod 600 .env
   ```

5. Start Neo4j from the work directory. Each work directory gets its own
   container, with data in `.research_agent/neo4j/`, published on `127.0.0.1`
   only:

   ```bash
   docker compose -f /path/to/research_agent/docker-compose.yml --project-directory . up -d
   ```

   To run two corpora at once, start the second with other ports, for example
   `NEO4J_BOLT_PORT=7688 NEO4J_HTTP_PORT=7475`, and set `neo4j.uri` in its
   `config.yaml` to `bolt://127.0.0.1:7688`.

6. Start Ollama (`ollama serve`, or open the desktop app).

7. Export API keys only if `config.yaml` uses a hosted provider:

   ```bash
   export ANTHROPIC_API_KEY=...
   export OPENAI_API_KEY=...
   export GROQ_API_KEY=...
   ```

   Bedrock uses your AWS credentials instead of an API key. Set
   `bedrock.region` and `bedrock.profile` in `config.yaml`, or leave them empty
   to use `AWS_REGION` and `AWS_PROFILE`.

## Usage

Run every command from inside the work directory:

```bash
cd my_research
python /path/to/research_agent/research_agent.py doctor   # check Neo4j, Ollama, models, keys
python /path/to/research_agent/research_agent.py init     # build the graph and index
python /path/to/research_agent/research_agent.py chat     # interactive session
```

| Command | Purpose |
|---|---|
| `init` | Build or resume the pipeline for `corpus/`. |
| `sync` | Apply added, changed, or removed PDFs. |
| `status` | Show corpus, graph, and model status. |
| `doctor` | Check dependencies and print fixes. |
| `chat` | Multi-turn chat with citations and `/why` traces. |
| `ask "<question>"` | One question; `--strategy`, `--json`, `--trace`. |
| `explore "<entity>"` | Show an entity's neighborhood; `--html` for a graph view. |
| `eval` | Run the benchmark and write a report; `--resume <run-id>` continues an interrupted run. |
| `export` | Export the graph to CSV or GraphML. |
| `serve` | Start the local FastAPI service on `127.0.0.1:8000`. |
| `ui` | Start the Streamlit app, or `--app gradio` for the chat demo. |

### Browsing the Graph

Open the Neo4j console at <http://127.0.0.1:7474> (user `neo4j`, password from
the work directory's `.env`). For example, who authored which papers:

```cypher
MATCH (r:Researcher)-[a:AUTHORED]->(p:Paper)
WITH p, r, a ORDER BY a.position
RETURN p.title, p.year, p.venue, collect(r.name) AS authors
```

Citations between papers in the corpus:

```cypher
MATCH (a:Paper)-[c:CITES]->(b:Paper) RETURN a.title, b.title, c.found_by
```

Full command reference, data model, and evaluation plan: [spec.md](spec.md).

## Development

```bash
conda activate research_agent
pytest
```

Integration tests that need Neo4j are marked and skipped unless Neo4j is
running.
