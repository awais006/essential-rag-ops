# Essential RAG

A minimal, dependency-light **Retrieval-Augmented Generation (RAG)** pipeline with **automated LLM evaluation**, wrapped in a full **MLOps/AIOps** toolchain: experiment tracking, a serving API, containerization, a CI quality gate, and monitoring. It wires together a tiny keyword retriever, a pluggable LLM backend (local **Ollama** or any **OpenAI-compatible** endpoint), and a **LangChain** generation chain, then scores the answers with **MLflow GenAI** evaluation.

It is built to be read end-to-end: no vector database, no cloud account required, and every moving part lives in one small module.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Features

- **Full RAG loop** — retrieve relevant context, then generate a grounded answer.
- **Pluggable LLM backend** — local Ollama by default; switch to OpenAI (or any compatible endpoint) with one env var; a deterministic `fake` backend for offline CI.
- **Automated evaluation** — runs a question set through the pipeline and scores every answer with four heuristic scorers via `mlflow.genai.evaluate`.
- **Experiment tracking** — explicit MLflow runs logging params, metrics, and artifacts (`tracking.py`).
- **Serving API** — the same chain exposed over HTTP with FastAPI (`/health`, `/query`, `/info`, `/metrics`).
- **Containerized** — one `docker compose up` brings up Postgres-backed MLflow, Ollama, and the API.
- **CI quality gate** — GitHub Actions runs lint, tests, and an eval-metric gate that fails the build on regressions.
- **Monitoring** — live Prometheus metrics on the API plus an offline metric-trend report.
- **Environment-driven config** — all settings come from env vars / a `.env` file (Pydantic `BaseSettings`), nothing hardcoded.
- **Tested** — pure scorer, retriever, and API logic covered by `pytest`.

---

## Architecture

**Data flow in one line:**

```
question → retrieve(CORPUS) → top-k docs → context → prompt | llm | parser → answer → 4 scorers → MLflow metrics
```

The same `chain()` is reused in two places — offline batch evaluation and the online serving API:

```mermaid
flowchart LR
    Q[question] --> RET["retrieve(query, top_k=2)"]
    RET --> DOCS[top-k docs]
    DOCS --> CTX[context string]
    CTX --> CHAIN["chain(): prompt | llm | StrOutputParser"]
    Q --> CHAIN
    CHAIN --> ANS[answer]

    subgraph eval["Batch evaluation — essential-rag"]
        ANS --> SC[4 scorers]
        SC --> MLF[("MLflow<br/>params, metrics, artifacts")]
    end

    subgraph serve["Online serving — rag-serve"]
        CHAIN --> API["FastAPI /query"]
        API --> PROM[("Prometheus /metrics")]
    end
```

**Containerized topology** (`docker compose up`) — an arrow means *must be ready first* (`depends_on`):

```mermaid
flowchart TB
    PG[("postgres<br/>backend store")] --> MLF["mlflow<br/>host 6001 to container 5000"]
    OLL["ollama<br/>11434"] --> INIT["ollama-init<br/>one-shot: pull qwen3.5:0.8b"]
    MLF --> API["api<br/>8000 — /health /query /info /metrics"]
    INIT --> API
    MLF --> EVAL["eval<br/>profile: tools — one-shot runner"]
```

**Component reference:**

| Stage | Module | What it does |
|-------|--------|--------------|
| Config | `config.py` | `Settings` / `get_settings()` — load settings from env/`.env`, cached once per process. |
| LLM factory | `llm.py` | `get_llm()` — builds `OllamaLLM`, `ChatOpenAI`, or the deterministic `FakeLLM` from settings. |
| Knowledge base | `corpus.py` | `CORPUS` — 7 in-memory docs `{id, content}`. |
| Retrieval | `retriever.py` | `retrieve(query, top_k=2)` — rank corpus by keyword overlap. |
| Generation | `chain.py` | `chain()` builds `prompt \| llm \| StrOutputParser`; `rag_predict_fn()` runs retrieve → generate. |
| Scoring | `scorers.py` | Pure pass/fail metric functions (no MLflow import, so they unit-test anywhere). |
| Tracking | `tracking.py` | Explicit MLflow logging helpers (params / metrics / artifacts), called inside an active run. |
| Orchestration | `evaluate.py` | Entry point; wires the chain, dataset, and scorers into `mlflow.genai.evaluate`. |
| Serving | `api.py` | FastAPI app: `/health`, `/query`, `/info`, `/metrics`; chain built once at startup. |

---

## MLOps features → concepts

The project doubles as a hands-on tour of *MLOps is everything around the model*. Each capability maps to the concept it demonstrates:

| Capability | Where it lives | MLOps / AIOps concept |
|------------|----------------|------------------------|
| Experiment tracking | `tracking.py`, `evaluate.py` (MLflow runs) | Reproducibility; params vs. metrics vs. artifacts; run history. |
| Deterministic offline eval | `scorers.py`, `evaluate.py`, `FakeLLM` (`llm.py`) | Testable eval logic; dependency-free evaluation. |
| Model serving | `api.py` (FastAPI) | Online serving, REST contract, health/readiness probes. |
| Containerization | `Dockerfile`, `docker-compose.yml` | Images & layers, service wiring, volumes, DB-backed store. |
| CI + quality gate | `.github/workflows/ci.yml`, `scripts/check_eval_gate.py` | Pipeline automation, eval-metric gating, regression thresholds. |
| Online observability | `/metrics` in `api.py` (Prometheus) | Request/latency telemetry, scrape-ready metrics. |
| Metric-trend monitoring | `scripts/report_trends.py` → `reports/trends.png` | Drift detection, metric trends across runs. |
| Operability | `Makefile`, this runbook | Runbooks, one-command ops, documentation as a deliverable. |

---

## Project structure

```
Essential RAG/
├── src/essential_rag/
│   ├── config.py        # Settings + get_settings() (env-driven)
│   ├── llm.py           # get_llm() — Ollama / OpenAI / FakeLLM factory
│   ├── corpus.py        # CORPUS: in-memory knowledge base
│   ├── retriever.py     # retrieve() — keyword-overlap retriever
│   ├── chain.py         # chain() + rag_predict_fn() — the RAG pipeline
│   ├── scorers.py       # pure scorer logic
│   ├── tracking.py      # explicit MLflow param/metric/artifact logging
│   ├── evaluate.py      # main() entry point + MLflow evaluation
│   └── api.py           # FastAPI serving app (/health /query /info /metrics)
├── scripts/
│   ├── check_eval_gate.py  # offline eval + threshold gate (used by CI)
│   └── report_trends.py    # metric-trend report → reports/trends.png
├── tests/
│   ├── test_api.py
│   ├── test_retriever.py
│   └── test_scorers.py
├── docker/
│   └── mlflow.Dockerfile   # DB-backed MLflow tracking server image
├── .github/workflows/
│   └── ci.yml              # lint → tests → eval gate → image build
├── reports/trends.png      # generated metric-trend plot
├── Dockerfile              # multi-stage uv build for the app/API
├── docker-compose.yml      # postgres + mlflow + ollama + api + eval
├── Makefile                # one-command ops (make help)
├── .env.example            # configuration template
├── pyproject.toml
└── README.md
```

---

## Prerequisites

- **Python 3.10+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **[Docker](https://docs.docker.com/)** + Compose (for the containerized stack)
- For the **local** (non-container) path: an **MLflow tracking server** and a **model backend** —
  either **[Ollama](https://ollama.com/)** running locally (default) or an **OpenAI-compatible** API key.

---

## Installation

```bash
# Clone
git clone <your-repo-url>
cd "Essential RAG"

# Install with uv (creates the virtualenv and installs deps + dev tools)
uv sync
```

<details>
<summary>Using pip instead of uv</summary>

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```
</details>

---

## Runbook

Every routine operation, with its raw command and its `make` shortcut (see [Makefile](#makefile)):

| Task | Command | Make |
|------|---------|------|
| Install deps | `uv sync` | `make install` |
| Lint | `uv run ruff check .` | `make lint` |
| Format | `uv run ruff format .` | `make format` |
| Unit tests | `uv run python -m pytest -q` | `make test` |
| Eval quality gate (offline, no servers) | `uv run python scripts/check_eval_gate.py` | `make gate` |
| **Start full stack** (containers) | `docker compose up` | `make up` |
| Stop the stack | `docker compose down` | `make down` |
| One-shot eval (container) | `docker compose run --rm eval` | — |
| Local MLflow server | `uv run mlflow server --port 6001` | `make mlflow` |
| Batch eval (local) | `uv run essential-rag` | `make eval` |
| Serve API (local) | `uv run rag-serve` | `make serve` |
| Metric-trend report | `uv run python scripts/report_trends.py` | `make trends` |

The two paths below expand on the **local** and **containerized** ways to run the pipeline.

---

## Configuration

Copy the template and edit as needed:

```bash
cp .env.example .env
```

Key settings (all optional — sensible defaults ship for local Ollama):

| Variable | Default | Purpose |
|----------|---------|---------|
| `MLFLOW_TRACKING_URI` | `http://localhost:6001` | MLflow tracking server. |
| `MLFLOW_EXPERIMENT` | `essential-rag` | Experiment name in the MLflow UI. |
| `LLM_BACKEND` | `ollama` | `ollama`, `openai`, or `fake` (offline/CI). |
| `LLM_MODEL` | `qwen3.5:0.8b` | Model tag/name passed to the backend. |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint (when `LLM_BACKEND=ollama`). |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API base (when `LLM_BACKEND=openai`). |
| `OPENAI_API_KEY` | _(empty)_ | API key (when `LLM_BACKEND=openai`). Keep it secret. |
| `API_HOST` | `127.0.0.1` | Host interface the serving API binds to (`rag-serve`). |
| `API_PORT` | `8000` | Port the serving API listens on. |

> `.env` is git-ignored — never commit real keys.

---

## Containerized (Docker Compose)

One command brings up the whole system — Postgres-backed MLflow, Ollama (with the model auto-pulled), and the API:

```bash
docker compose up
# MLflow UI → http://localhost:6001
# API       → http://localhost:8000
```

Run a one-shot evaluation against the containerized MLflow (the `eval` service is behind the `tools` profile, so it does not start with `up`):

```bash
docker compose run --rm eval
```

Tear everything down with `docker compose down` (add `-v` to also drop the volumes).

_(screenshot: MLflow run UI showing params/metrics/artifacts — add under `docs/img/`)_

---

## Running the evaluation (local)

**1. Start an MLflow tracking server** (in its own terminal):

```bash
mlflow server --port 6001
```

**2. Prepare the model backend.** For the default Ollama backend, pull the model:

```bash
ollama pull qwen3.5:0.8b
```

For the OpenAI backend instead, set `LLM_BACKEND=openai` and `OPENAI_API_KEY` in `.env`.

**3. Run the pipeline evaluation:**

```bash
uv run essential-rag                 # via the installed console script
uv run python -m essential_rag.evaluate   # or as a module
```

You'll get aggregate metrics and a per-sample table in the console, and a full run logged to the MLflow UI at **http://localhost:6001**.

---

## Serving API

The same retrieval + generation chain used in batch evaluation is also exposed as an online HTTP service (FastAPI), so you can query it interactively and operate it like a deployed model. The chain is built once at startup and reused across requests.

```bash
uv run rag-serve
# http://127.0.0.1:8000 by default — override with API_HOST / API_PORT
```

| Method & path | Purpose |
|---------------|---------|
| `GET /health` | Readiness probe — `200` once the chain is built, `503` otherwise. |
| `POST /query` | Answer a question: `{"question": "..."}` → `{answer, sources}` (reuses the eval chain). |
| `GET /info` | Active model/prompt configuration (backend, model, prompt version, retriever `top_k`). |
| `GET /metrics` | **Prometheus metrics** — request counts and latency, for scraping (see [Monitoring](#monitoring)). |

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/query \
  -H 'content-type: application/json' \
  -d '{"question": "What is retrieval-augmented generation?"}'
curl -s http://127.0.0.1:8000/metrics        # Prometheus text exposition format
```

_(screenshot: a `/query` response and the `/metrics` output — add under `docs/img/`)_

---

## Quality gate (CI)

Every push and pull request runs `.github/workflows/ci.yml`: `uv sync` → `ruff check` → `ruff format --check` → `pytest` → **eval gate** → Docker image build.

The gate runs the evaluation with the deterministic `fake` backend (no Ollama, no MLflow server needed) and **fails the build** if any scorer's mean falls below the threshold:

```bash
uv run python scripts/check_eval_gate.py
# EVAL_GATE_THRESHOLD defaults to 0.7; the script self-configures LLM_BACKEND=fake
# and a throwaway sqlite store, so it runs anywhere with no servers.
```

This is the core LLMOps idea — **gating a release on evaluation metrics**, deterministically, in CI.

---

## Monitoring

Observability comes from two complementary angles:

- **Online (serving).** `GET /metrics` exposes live `http_requests_total` (labelled by method/path/status) and `http_request_duration_seconds` (a latency histogram) in Prometheus format. Point a Prometheus scraper at it to watch request volume, errors, and latency over time. The `/metrics` endpoint excludes itself from these counters.
- **Offline (eval quality).** `scripts/report_trends.py` reads MLflow run history, reports each scorer metric across runs, flags any regression versus the previous run, and saves a trend plot:

  ```bash
  uv run python scripts/report_trends.py
  ```

  Run it against the **persistent** tracking server where your evals accumulate (`http://localhost:6001`), not the throwaway store the CI gate uses — a time series only exists where runs pile up.

![Eval metric trends](./reports/trends.png)

---

## How it works

1. **Entry** — the `essential-rag` console script calls `evaluate.main()`, which configures logging and calls `evaluate()`.
2. **Setup** — `evaluate()` points MLflow at the tracking server, sets the experiment, and enables `mlflow.langchain.autolog()`.
3. **Build the chain once** — `rag_chain = chain()` composes `prompt | llm | StrOutputParser()`, where `llm` comes from `get_llm()` reading the active `Settings`.
4. **Evaluate** — `mlflow.genai.evaluate` runs each question in `eval_dataset` through `rag_predict_fn(question, rag_chain)`:
   - `retrieve(question)` ranks the corpus by keyword overlap and returns the top 2 docs,
   - their content is joined into a `context` string,
   - `rag_chain.invoke({question, context})` fills the prompt, the LLM generates, and the parser returns a plain-text answer.
5. **Score & report** — four scorers grade each answer; MLflow aggregates the metrics and per-sample results, which are printed and logged to the UI.

### Scorers

| Scorer | Passes when… |
|--------|--------------|
| `is_not_empty` | the answer is non-empty / not whitespace. |
| `not_hallucinating` | the answer does **not** contain a refusal phrase (e.g. "I don't know based on…"). |
| `keyword_present` | the expected keyword for that question appears in the answer. |
| `response_length_ok` | the answer is between **5 and 100** words. |

---

## Testing

The retriever, scorers, and API are covered by `pytest` — the retriever and scorers are pure functions, so they run with no LLM or server:

```bash
uv run python -m pytest
```

> Run pytest via `python -m pytest` (not bare `uv run pytest`) so it executes inside the project
> venv and sees all dependencies, even if another `pytest` is on your system `PATH`.

---

## Switching the LLM backend

The backend is selected entirely by configuration — no code changes:

```dotenv
# .env — use an OpenAI-compatible endpoint
LLM_BACKEND=openai
LLM_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-...
```

`get_llm()` reads these and builds the matching client; the rest of the pipeline is unchanged.

---

## Makefile

Common operations are wrapped as `make` targets (see the [Runbook](#runbook) for the full mapping):

```bash
make help      # list all targets
make install   # uv sync
make test      # uv run pytest -q
make gate      # offline eval + threshold gate
make up        # docker compose up
make serve     # uv run rag-serve
make trends    # regenerate reports/trends.png
```

> **Windows note:** `make` is not bundled with Windows. The recipes themselves are cross-platform (they call `uv`/`docker`), but you need a `make` binary — install it with `scoop install make` or `choco install make`, or run the targets under Git Bash / WSL. On PowerShell without `make`, run the raw commands from the Runbook table instead.

---

## Known limitations & next steps

Scoping is deliberate — this is a learning/portfolio project, not a production system:

- **Lexical retrieval only.** The retriever is a keyword-overlap baseline over an in-memory corpus — no embeddings or vector store. *Next:* semantic/vector retrieval (e.g. FAISS/Chroma).
- **No cloud IaC.** Everything runs locally via Docker Compose; there is no Terraform/managed deployment. *Next:* a cloud deployment stage.
- **API is unauthenticated.** No auth, rate-limiting, or TLS — fine for local operation, not for exposure.
- **Monitoring is scrape-ready but not automated.** `/metrics` is live and `report_trends.py` exists, but nothing scrapes Prometheus or runs the trend report on a schedule yet. *Next:* a Prometheus/Grafana service in compose and a scheduled (cron) GitHub Action driving the trend report.
- **Model Registry not yet used.** Runs are tracked, but the prompt/pipeline is not registered as a versioned MLflow Model Registry entry (now unblocked by the DB-backed server). *Next:* register and promote versions.

---

## License

[MIT](./LICENSE) © Muhammad Awais
