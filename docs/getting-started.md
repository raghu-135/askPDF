# Getting started

## Prerequisites

- Docker and Docker Compose
- An OpenAI-compatible chat provider: LM Studio, Ollama, Docker Model Runner,
  or a hosted API such as OpenRouter

## Configure the environment

Copy the example environment file:

    cp .env.example .env

`docker compose up` runs a one-shot `env-secrets` job (same pattern as
`env-secrets`) that replaces the `replace-with-...` service secrets (admin
token, runtime tokens, MCP context secret) and writes them into the stack.
It does not invent `OPENAI_API_KEY`. You do not need Python on the host.

At minimum, set the LLM provider block in `.env`:

- `LLM_API_URL`
- `OPENAI_API_KEY` when the server requires a Bearer token; leave empty for local servers

The complete variable inventory and service ownership are documented in
[Configuration](configuration.md).
See the README for copy-paste local vs OpenRouter examples.

### Docker Model Runner

    docker model pull ai/qwen3:latest
    docker model pull ai/nomic-embed-text-v1.5:latest

    LLM_API_URL=http://host.docker.internal:12434
    OPENAI_API_KEY=

### Ollama

    ollama pull llama3.2
    ollama pull nomic-embed-text

    LLM_API_URL=http://host.docker.internal:11434
    OPENAI_API_KEY=

### LM Studio

Start the local server, download a chat model and embedding model, then use:

    LLM_API_URL=http://host.docker.internal:1234/v1
    OPENAI_API_KEY=

The selected chat model must support tool calling. The control plane also
requires a compatible embedding model and may use a local reranker. Remote
embedding models need a registered Hugging Face tokenizer; the rag-service
image prefetches those tokenizers at build time.

### OpenRouter (or other hosted OpenAI-compatible APIs)

    LLM_API_URL=https://openrouter.ai/api/v1
    OPENAI_API_KEY=sk-or-replace-with-your-key

The control plane lists OpenRouter embedding models from the provider catalog.
Models defined in `rag_service/config/embedding_models.json` use exact Hugging
Face tokenizers (Qwen3, GTE, E5, BGE, MiniLM, LFM, Nomic, and aliases). Other
ids use generic tiktoken chunking; add a catalog entry when you need exact
prefixes or tokenizers, and remove entries you do not want prefetched in the image.

## Start askPDF

When `COMPOSE_PROFILES` includes `hermes` (the default in `.env.example`), materialize
the pinned Hermes upstream checkout before the first build:

    bash scripts/ensure_hermes_upstream_clone.sh

    docker compose up --build

Open http://localhost:3000.

The default Compose stack includes the frontend, control plane, PostgreSQL,
Weaviate, browser capture, and LangGraph runtime. `.env.example` sets
`COMPOSE_PROFILES=hermes`, so Hermes starts with the default product services unless you change it.

## Stop and restart

    docker compose down
    docker compose up --build

Persistent database and content volumes are retained unless explicitly removed.

## Development frontend

For frontend hot reload, pass `docker-compose.development.override.yml` (dev bind
mounts and `npm run dev`). Ports stay in the Compose YAML, not `.env`.

    docker compose -f docker-compose.yml -f docker-compose.development.override.yml up --build

A second parallel product stack on alternate host ports is not implemented in
Compose today; use a distinct Compose project name (`-p …`) only for
experimenting with the default service set.

## Operational checks

- Frontend: http://localhost:3000
- Control plane: http://127.0.0.1:8000/health (bound to localhost)
- Control-plane readiness, including the LangGraph probe: http://127.0.0.1:8000/ready

LangGraph `/startupz` and `/readyz` and Hermes `/readyz` are container-local.
The default `docker-compose.yml` does not publish `:8100` or `:8200` on the
host. Browser capture is on http://127.0.0.1:8090. Weaviate (`:8080`) and
PostgreSQL (`:5432`) are published on all interfaces in the example Compose
file; keep them off shared networks.

See [Security](security/tool-approval.md) and
[Runtime operations](runtimes/operations.md).
