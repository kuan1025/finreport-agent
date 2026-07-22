# FinReport Agent

**A verifiable financial-report Q&A agent** over SEC 10-K filings, built with LangGraph.

Ask it a question about a 10-K and every figure it returns is either traceable to a
cited page of the filing or the result of sandboxed, provenance-checked Python
arithmetic. When it can't prove an answer, **it refuses instead of guessing.**

```
Q: Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22?

A: AMD's quick ratio for FY22 is approximately 1.57, calculated by dividing its quick
   assets (cash and cash equivalents of $4,835M, short-term investments of $1,020M, and
   net accounts receivable of $4,126M) by its total current liabilities (accounts payable
   $2,493M, payables to related parties $463M, accrued liabilities $3,077M, and other
   current liabilities $336M) (p. 56).
```

```
Q: What was Apple's total net sales in fiscal 2019?   [asked against the 2022 10-K]

A: No supporting evidence was found in the filing.   (refused: true)
```

The design thesis: **LLMs handle probabilistic understanding and generation;
deterministic code handles validation and execution. An LLM never grades its own work.**

---

## Why this is hard, and where this lands

FinanceBench (Islam et al., 2023, Stanford + Patronus AI [1]) is a deliberately difficult
benchmark of 150 real questions over SEC filings. The original paper reports that
**GPT-4-Turbo with a retrieval system answers only ~19% correctly** — it fails 81% of
the time [1]. A later paper that specifically optimized the RAG pipeline reached 47%, and
55% with a domain-specialized embedding model [2].

This system, using an **open-source model (Gemma) and a self-built pipeline**, scores
**51% correct on a 45-question subset** — in the same band as specialized-research RAG,
and ~2.7× GPT-4 with basic RAG. Patronus (the benchmark's authors) note the domain isn't
yet reliable enough for unsupervised financial analysis; "not production-ready" is the
field's reality, not a shortfall of this project. The goal here was never a leaderboard
score — it was a **verifiable** system with a low, well-understood failure profile and a
measurable iteration history.

| Configuration | Correct | Source |
|---|---|---|
| GPT-4-Turbo + basic RAG | 19% | Islam et al. 2023 [1] |
| Optimized RAG + GPT-4o | 47% | Anderson et al. 2024 [2] |
| Optimized RAG + specialized (BAM) embeddings | 55% | Anderson et al. 2024 [2] |
| **This system (Gemma, self-built)** | **51%** | this project [3] |

<sub>The comparison is indicative, not a like-for-like benchmark: the cited papers use the
150-question shared-vector-store setting, while this project reports 45 questions across
10 filings with per-document retrieval and judge v3 (see Methodology note below). The
external figures are reproduced from the sources cited; see [References](#references).</sub>

---

## Architecture

### Agent flow

```mermaid
flowchart TD
    Q([question]) --> ROUTER[router<br/>classify type · pick model tier]
    ROUTER --> NAV[navigator<br/>route to 10-K sections]
    NAV --> RET[retriever<br/>hybrid search: FTS + vector, RRF]

    RET --> QCHECK{qualitative?}
    QCHECK -->|yes| QUAL[qual_assembler<br/>summarize from chunks]
    QCHECK -->|no| EVID[evidence<br/>structured extraction]

    EVID --> PLAN[planner<br/>needs calculation?]
    PLAN -->|yes| CALC[calculator<br/>codegen + sandbox]
    PLAN -->|no| ASM[assembler]

    CALC -->|self-repair loop · max 3| CALC
    CALC --> ASM

    ASM --> RCHECK{refused?}
    RCHECK -->|yes · retry max 2| RET
    RCHECK -->|no| VER[verifier<br/>independent check]

    VER --> VCHECK{verified?}
    VCHECK -->|no · retry max 2| RET
    VCHECK -->|yes / refused| DONE([answer + citations])

    QUAL --> QRCHECK{refused?}
    QRCHECK -->|yes · retry max 2| RET
    QRCHECK -->|no| DONE

    classDef guard fill:#ffe0ef,stroke:#c0398a,color:#000
    class EVID,CALC,ASM,VER guard
```

### Offline ingestion pipeline

```mermaid
flowchart LR
    PDF[10-K PDF] --> PARSE[PyMuPDF parse<br/>prose chunks + tables to markdown<br/>keep physical page numbers]
    PARSE --> CLEAN[clean<br/>strip NUL / control chars]
    CLEAN --> DB[(PostgreSQL)]
    DB --> TSV[tsvector<br/>GIN index · full-text]
    DB --> EMB[BGE embeddings<br/>1024-dim · pgvector]

    subgraph RETRIEVAL[query time]
      FTS[full-text search] --> RRF[Reciprocal<br/>Rank Fusion]
      VEC[vector search] --> RRF
    end

    TSV -.-> FTS
    EMB -.-> VEC
```

**Hybrid retrieval:** Postgres full-text search (exact financial terms) + cosine vector
search (paraphrase — "how much money did Apple make" → the income statement, with zero
shared keywords), fused via Reciprocal Rank Fusion, which uses ranks only and is therefore
immune to the score-scale mismatch between the two legs.

---

## Defense in depth 



| # | Guardrail | The failure it kills |
|---|---|---|
| 1 | **AST numeric provenance** — every numeric literal in generated code must exist in the evidence set (plus a tiny math-constant allowlist) | Transcription hallucination: the model once wrote `393428` for `394,328` — a 0.05pp error invisible to humans and LLM verifiers. Static analysis caught it and guided a successful self-repair |


**Sandboxed execution:** LLM-generated arithmetic runs in a fresh, isolated interpreter
(`python -I`) via subprocess, with a builtin allowlist (~10 pure functions), no imports,
no I/O, and a hard timeout. The self-repair loop feeds the full error history plus the
last code back into the prompt — single-error feedback was observed to oscillate (fixing
error B reverted the fix for error A).


---

## Evaluation-driven development

The whole system was built against a custom eval harness that judges every answer into
four classes — **correct / hallucination / correct-refusal / wrong-refusal** — plus a
retrieval hit-rate (did the retrieved pages include the gold evidence page). Wrong
refusals are tracked explicitly so the agent can't "win" by learning to always refuse.


**Frozen baseline (Gemma + judge v3, 45 questions, 10 filings):**

| Metric | Value |
|---|---|
| Correct | 51% |
| Hallucination | 31% |
| Wrong refusal | 18% |
| Retrieval hit-rate | 58% |

The failure profile matters as much as the headline: wrong-refusals (the system honestly
saying "I can't verify this") are nearly as common as hallucinations, which is the
intended trade-off for a financial tool — a system that refuses is far safer than one that
confidently fabricates.

### Two ablations — both reverted as net-negative

Rigorous evaluation means being willing to prove your own ideas wrong:

- **Query rewriting** raised retrieval hit-rate (58%→64%) but *lowered* accuracy (51%→47%).
  Root cause: FinanceBench calculation questions embed data-source constraints in their
  instructions ("D&A *from the cash flow statement*"); a clean query changed the retrieved
  chunk mix, causing the evidence extractor to pull a figure from the wrong source.

  **retrieval-metric gains don't guarantee task-metric gains; instructions can be
  answer constraints, not noise.**
---

## Engineering highlights 

- **Model tiering** — generation-class work on the strong tier, verification on the cheap
  tier (checking is easier than generating).
- **Self-healing retrieval** — on a refusal, the assembler names the missing figure and the
  retriever issues a focused top-up query for it. This killed a class of multi-component
  calculation failures (e.g. PepsiCo EBITDA-less-capex, which needs operating income + D&A
  + capex from two different statements).

---

## Known limitations

Honest accounting of where it breaks and why — this is the roadmap, not an apology.

- **Table parsing is the dominant failure source.** Complex financial tables (variance
  tables, multi-column layouts) are flattened imperfectly by the PyMuPDF-based parser,
  causing column misalignment. Example: asked for Services' share of Apple's FY2022 net
  sales (correct: ~19.8%), the system extracted a stray "5%" from a misaligned variance
  table. Most FinanceBench questions are table-based, making this the highest-leverage
  future improvement — likely a dedicated table extractor (camelot/pdfplumber) or
  vision-based table reading. *Note: the guardrails catch fabricated numbers, but not a
  number that genuinely exists in a mis-parsed table — a real boundary of the approach.*
- **Cross-industry metric applicability.** Questions like "gross margin for a financial-
  services firm" (which doesn't report one) are partially handled by prompting, but the
  model still sometimes forces a calculation instead of stating the metric doesn't apply.
- **Complex multi-statement calculations** (e.g. effective-tax-rate reconciliations) can
  exhaust the retry budget with high latency before refusing.

---

## Tech stack

Python 3.12 · LangGraph · LangChain · PostgreSQL 16 + pgvector (Docker) · PyMuPDF ·
sentence-transformers (`BAAI/bge-large-en-v1.5`, local, 1024-dim) · FastAPI · Pydantic /
pydantic-settings · Providers: Gemini.

## Quick start

```bash
# 1. Start the vector database (schema auto-applied on first init)
docker compose up -d

# 2. Install the project (editable, src-layout)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env          # add your API key(s)

# 3. Ingest the FinanceBench 10-K filings (first run only)
python scripts/batch_ingest.py

# 4. Serve the agent
uvicorn finagent.main:app --reload
```

```bash
# Ask a question
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the quantity of restructuring costs directly outlined in Pepsico income statements for FY2022?","doc_name":"PEPSICO_2022_10K"}'
```

> **Deployment note:** For a production topology
> (containerized API, scheduled EDGAR ingestion, object storage, observability), see
> [`DEPLOYMENT.md`](./DEPLOYMENT.md).

## Project structure

```
src/finagent/
├── config.py          # pydantic-settings; values from .env / env vars
├── graph/
│   ├── state.py       # AgentState + Evidence (Pydantic, validated hand-offs)
│   ├── llm.py         # provider-agnostic model factory (tiering + quirks)
│   ├── build.py       # graph wiring: nodes, conditional edges, loops
│   └── nodes/         # router, rewriter, navigator, retriever, evidence,
│                      # planner, calculator, assembler, qual_assembler, verifier
├── ingest/            # PDF parsing, chunking, local embeddings, indexing
├── db/                # schema.sql + DAO (FTS, vector, RRF hybrid search)
└── api/               # FastAPI app (/ask, /health)
eval/                  # harness + versioned judge + results
```



---



## References

1. Islam, P., Kannappan, A., Kiela, D., Qian, R., Scherrer, N., & Vidgen, B. (2023).
   *FinanceBench: A New Benchmark for Financial Question Answering.* arXiv:2311.11944.
   https://arxiv.org/abs/2311.11944 · Dataset: https://github.com/patronus-ai/financebench
2. Anderson, et al. (2024). *Greenback Bears and Fiscal Hawks: Finance is a Jungle and
   Text Embeddings Must Adapt.* arXiv:2411.07142. https://arxiv.org/abs/2411.07142
   (reports the improved-RAG 47% and BAM-embedding 55% figures on FinanceBench).
3. This project. 45-question subset, Gemma + judge v3; see the eval harness in `eval/`
   and the full development log in `ARCHITECTURE.md`.

<sub>External accuracy figures are reproduced from the cited papers and were verified
against the arXiv sources. This project is not affiliated with Patronus AI or the paper
authors; FinanceBench data is used under its open-source release.</sub>
