# FinReport Agent

**A verifiable financial-report Q&A agent** over SEC 10-K filings, built with
LangGraph. It doesn't just answer questions about financial statements — every
figure it outputs is either traceable to a cited page of the filing or the result
of sandboxed, provenance-checked Python arithmetic. When it can't prove an answer,
it refuses instead of guessing.

> Ask: *"What percentage of Apple's fiscal 2022 total net sales came from Services?"*
>
> Answer: *"Services accounted for approximately 19.81% of Apple's total net sales
> in fiscal 2022, calculated from Services net sales of 78,129 USD millions and
> Total net sales of 394,328 USD millions (p. 32)."*

The core thesis: **LLMs handle probabilistic understanding and generation;
deterministic code handles validation and execution. An LLM never grades its own
work.**

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
                 │                LangGraph agent               │
                 │                                              │
 question ──► retriever ──► evidence ──► planner ──┬─► calculator ─┐
                 ▲          (structured   (needs    │   (codegen +  │
                 │           extraction)   calc?)   │    sandbox,   │
                 │                                  │    self-repair│
                 │                                  │    loop ≤3)   │
                 │                                  ▼               ▼
                 │                              assembler ◄─────────┘
                 │                                  │
                 │                     refused ─────┼────► END
                 │                                  ▼
                 └──── not verified ◄─────────── verifier ──► END
                       (retry ≤2, wider top_k)   (independent,
                                                  cheap model)
```

**Data pipeline** (offline): 10-K PDF → PyMuPDF table-aware parsing (prose chunks
with overlap + tables converted to markdown, physical page numbers preserved) →
PostgreSQL, where each chunk gets both a generated `tsvector` (GIN-indexed
full-text) and a 1024-dim pgvector embedding (local BGE model).

**Hybrid retrieval**: two legs — Postgres full-text search (exact financial
terminology) and cosine-distance vector search (paraphrase, e.g. *"how much money
did Apple make"* → the income statement, zero shared keywords) — fused with
Reciprocal Rank Fusion, which uses only ranks and is therefore immune to the
score-scale mismatch between the legs.

---

## Defense in Depth — the interesting part

Five guardrails, all deterministic where possible, each one motivated by a real
observed failure:

| # | Guardrail | What it kills |
|---|---|---|
| 1 | **Structured evidence extraction** — downstream nodes may only use `Evidence(label, value, unit, page, quote)` objects, never raw text | Free-form hallucination becomes a detectable data-flow violation |
| 2 | **AST numeric provenance** — `ast.parse` + `ast.walk` over generated code; every numeric literal must exist in the evidence set (plus a tiny math-constant allowlist) | Transcription hallucination: the model once wrote `393428` for `394,328` — a 0.05pp error invisible to humans and LLM verifiers alike. Static analysis caught it and the error message guided a successful self-repair |
| 3 | **Calculation-required ⇒ result-required** — if the planner demanded arithmetic and the sandbox produced nothing, the assembler refuses by rule | Mental-math fallback: with the calculator down, the model once confidently answered 27% (truth: 19.8%) |
| 4 | **Structured refusal** — `refused: bool` is emitted by the same structured output as the answer, never inferred by string-matching LLM prose | Fragile intent parsing (`startswith("I cannot answer")` failed the first time the model phrased it differently) |
| 5 | **Independent verifier** — a cheaper model checks figure-to-evidence support only; computed results are injected as trusted evidence | Unsupported figures reaching the user; also prevents correct derived values from being wrongly rejected |

**Sandboxed execution**: LLM-generated arithmetic runs under
`exec(code, {"__builtins__": ALLOWLIST}, ns)` — a whitelist (not blacklist) of
~10 pure functions; no imports, no I/O. The self-repair loop feeds the full
error history (capped) plus the last code back into the prompt — single-error
feedback was observed to oscillate (fixing error B reverted the fix for error A).

**Code generation uses plain text + regex fence-stripping, not structured
output** — forcing code through JSON tool-calling makes models juggle escaping
and code simultaneously; weaker models collapse entirely (one literally returned
the string `"python"` as its code).

---

## Engineering Highlights 

- **Model tiering** — generation-class work (extraction, planning, codegen,
  answering) on the strong tier; verification on the cheap tier, because checking
  is easier than generating.
- **Observability by construction** — LangGraph nodes return delta dicts;
  `graph.stream` therefore yields a per-node execution trace for free. This
  exposed a "right for the wrong reasons" run where two errors cancelled into a
  correct answer — the reason evaluation must score *process*, not just answers.
- **Retrieval trade-offs understood** — Postgres `ts_rank` is *not* BM25 (no IDF,
  no length normalization); RRF was chosen partly because rank-only fusion makes
  that irrelevant. The AND semantics of `websearch_to_tsquery` produce measured
  zero-hit failures on paraphrased questions — the documented, demonstrated
  motivation for the vector leg.


---

## Tech Stack

Python 3.12 · LangGraph 1.2 · LangChain 1.3 · PostgreSQL 16 + pgvector (Docker) ·
PyMuPDF · sentence-transformers (`BAAI/bge-large-en-v1.5`, local, 1024-dim) ·
pydantic / pydantic-settings · Providers: Gemini / Groq / Ollama.

## Getting Started

```bash
# 1. database (pgvector; schema auto-applied on first init)
docker compose up -d

# 2. environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your API key(s)

# 3. ingest one filing (FinanceBench naming), then embed
python -c "from finagent.ingest.indexer import index_document; \
  index_document('data/APPLE_2022_10K.pdf', company='APPLE', doc_type='10K', fiscal_year=2022)"
python script/backfill_embeddings.py

# 4. ask
python script/ask_demo.py
```

## Project Structure

```
src/finagent/
├── config.py          # pydantic-settings; values come from .env / env vars
├── graph/
│   ├── state.py       # AgentState + Evidence (Pydantic, validated hand-offs)
│   ├── llm.py         # provider-agnostic model factory (tiering + quirks)
│   ├── build.py       # graph wiring: nodes, conditional edges, both loops
│   └── nodes/         # retriever, evidence, planner, calculator, assembler, verifier
├── ingest/            # EDGAR/PDF parsing, chunking, local embeddings, indexing
└── db/                # schema.sql + DAO (FTS, vector, RRF hybrid search)
script/                # demos: search comparison, end-to-end Q&A (streamed trace)
eval/                  # (week 2) FinanceBench harness: correct / hallucination /
                       # correct-refusal / wrong-refusal + per-question cost
```

## Evaluation (in progress)

FinanceBench 150 questions + FinQA subset, judged into four classes —
**correct / hallucination / correct refusal / wrong refusal** — plus per-question
token cost via LangSmith. Wrong refusals are tracked explicitly so the agent
cannot "win" by learning to always refuse. Planned ablations: AST-guardrail
trigger rate under strong models; structured-output vs plain-text code channel;
predefined tools vs code generation for the two most frequent formulas.


