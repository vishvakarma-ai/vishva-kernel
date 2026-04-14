# Vishva Kernel

> The local AI Agent runtime — the heart of Vishvakarma.

The Vishva Kernel runs as a local FastAPI server on `localhost:8000`. It is responsible for:

- Loading and executing `.vk` agent packages
- Routing LLM calls to OpenAI, Anthropic, Ollama, or any OpenAI-compatible API
- Managing agent lifecycle: install → load → execute → stream output → history
- Storing execution history locally in SQLite
- Exposing a REST + SSE + WebSocket API for the UI and CLI

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment file
cp .env.example .env

# Start the kernel
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Or using the CLI:
```bash
pip install vishvakarma
vk serve
```

## API Reference

The interactive API docs are available at `http://localhost:8000/api/docs` when the kernel is running.

### Key Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Kernel health check |
| GET | `/api/agents` | List installed agents |
| GET | `/api/agents/{id}` | Agent detail |
| POST | `/api/agents/install` | Install agent from Hub (SSE) |
| DELETE | `/api/agents/{id}` | Remove agent |
| POST | `/api/run/{agent_id}` | Run agent (SSE streaming) |
| GET | `/api/run/history` | Run history |
| GET | `/api/settings` | Kernel settings |
| POST | `/api/settings` | Update settings |
| GET | `/api/marketplace/search` | Search Vishva Hub |
| WS | `/ws/status` | Real-time kernel status |

### Running an Agent

```bash
curl -X POST http://localhost:8000/api/run/web-researcher \
  -H "Content-Type: application/json" \
  -H "X-LLM-API-Key: sk-your-openai-key" \
  -H "X-LLM-Provider: openai" \
  -d '{"input": "What is the latest news about AI?"}' \
  --no-buffer
```

## Security Model

**API keys are NEVER stored by the kernel.**

- The browser (vishva-ui) reads the key from localStorage
- The key is sent in the `X-LLM-API-Key` HTTP header per request
- The kernel passes it directly to the LLM provider SDK
- The key is discarded as soon as the request completes
- No key is ever written to disk, logs, or the database

## Project Structure

```
vishva-kernel/
├── main.py                  # FastAPI entry point
├── core/
│   ├── kernel.py            # Main orchestrator
│   ├── agent_loader.py      # Loads .vk packages
│   ├── agent_runner.py      # Executes agents via LangGraph
│   ├── llm_router.py        # Routes to LLM providers
│   ├── memory_manager.py    # Manages agent memory
│   └── package_manager.py   # Install/update/remove agents
├── api/
│   ├── routes/              # FastAPI routers
│   └── schemas/             # Pydantic v2 models
├── db/
│   └── local.py             # SQLite (SQLAlchemy async)
├── agents/                  # Installed .vk packages
├── requirements.txt
├── .env.example
├── docker-compose.yml       # Redis (optional)
└── README.md
```

## Docker (Optional — Redis Only)

The kernel itself runs natively. Redis is only needed if you enable Celery task queuing.

```bash
docker-compose up -d redis
```
