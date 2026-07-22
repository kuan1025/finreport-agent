# Deployment

This document describes how the system runs locally today and how it would be deployed to
production. The local setup is real and runnable; the cloud topology is a **design** —
included to show the reasoning, not because the project is hosted on AWS.

---

## Local (current)

The design principle: **containerize the stateful service (the database), run the
application locally for fast iteration.** The API imports the compiled LangGraph once at
startup and reuses it across requests; the embedding model (local BGE, ~1.3 GB) is loaded
lazily and cached in-process.

```mermaid
flowchart LR
    DEV[developer / curl] -->|HTTP :8000| API[FastAPI + uvicorn<br/>local process]
    API --> GRAPH[LangGraph agent<br/>compiled once]
    GRAPH --> BGE[BGE embeddings<br/>in-process · cached]
    GRAPH -->|SQL| PG[(pgvector<br/>Docker container)]
    GRAPH -->|HTTPS| LLM[LLM provider API<br/>Gemma / Groq]
    GRAPH -.->|traces| LS[LangSmith]
```

```bash
docker compose up -d                    # pgvector (schema auto-applied)
pip install -e .
uvicorn finagent.main:app --reload      # API on :8000
```



---

## Production (design)

```mermaid
flowchart TB
    subgraph Ingestion[Scheduled ingestion]
      EB[EventBridge<br/>cron: nightly] --> IJOB[ECS task<br/>parse + embed]
      EDGAR[SEC EDGAR] --> IJOB
      IJOB --> S3[(S3<br/>raw PDFs)]
      IJOB --> RDS[(RDS Postgres<br/>+ pgvector)]
    end

    subgraph Serving[Serving]
      ALB[Application<br/>Load Balancer] --> SVC[ECS Fargate service<br/>API + agent · autoscaled]
      SVC --> RDS
      SVC --> EMBSVC[embedding endpoint<br/>SageMaker / self-hosted]
      SVC --> LLM[LLM provider<br/>or self-hosted vLLM]
    end

    subgraph Obs[Observability]
      SVC -.-> CW[CloudWatch<br/>logs / metrics / alarms]
      SVC -.-> LS[LangSmith<br/>per-node traces + cost]
      IJOB -.-> CW
    end

    USER[client] -->|HTTPS| ALB
    SECRETS[Secrets Manager] -.->|API keys| SVC
    SECRETS -.->|API keys| IJOB
```

### Component choices and reasoning

**Compute — ECS Fargate (serving) + ECS scheduled tasks (ingestion).** The API is a
stateless container behind an ALB, autoscaled on request load. Ingestion is a fundamentally
different workload — a long-running batch job, not a request handler — so it runs as a
separate scheduled task, not inside the API.

**Database — RDS PostgreSQL with pgvector.** The single most important architectural point:
**full-text search and vector search live in one database.** No separate vector store
(Pinecone/Weaviate) to keep in sync with the relational data — one query can hard-filter by
`document_id`, run `ts_rank`, and compute cosine distance. RDS gives managed backups,
failover, and read replicas if retrieval load grows.

**Ingestion — EventBridge-scheduled, EDGAR-sourced.** New filings appear on SEC EDGAR on a
predictable cadence; a nightly EventBridge rule triggers an ECS task that pulls new 10-Ks,
parses, embeds, and upserts. The upsert is **idempotent per stage** (a lesson paid for in
development): a re-run skips already-parsed documents but still backfills any missing
embeddings, so a crash mid-batch is recoverable, not corrupting.

**Embeddings — a decision point.** Locally the BGE model runs in-process. In production
there are two options, and the choice is a real trade-off:
- *Self-hosted embedding endpoint* (SageMaker or a small GPU service) — keeps the 1.3 GB
  model out of the API image, lets serving and embedding scale independently, no per-call
  cost. Preferred when volume is high.
- *Managed embedding API* — simpler, no infra, but adds latency and per-call cost and
  reintroduces a rate-limit dependency. Fine at low volume.
  The `llm.py` factory abstraction means switching is a config change, not a code change.

**Object storage — S3 for raw PDFs.** 

**Secrets — Secrets Manager, never in the image.** `pydantic-settings` reads configuration
from environment variables with `.env` as a local fallback; in production the same code
reads injected secrets. Identical code path in both environments

**Observability — CloudWatch + LangSmith, two layers.** CloudWatch covers infrastructure
(container health, latency, error rates, alarms). LangSmith covers the agent (per-node
traces, token cost per question, which guardrail fired). The second layer is what makes an
LLM system debuggable — a 500 in CloudWatch tells you *that* it failed; the LangSmith trace
tells you the evidence extractor pulled a figure from a mis-parsed table.


