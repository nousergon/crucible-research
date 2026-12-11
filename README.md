# alpha-engine-research

> Part of [**Crucible**](https://nousergon.ai) — a [Nous Ergon](https://nousergon.ai) product: a harness for rigorous AI/ML experiments in finance, an equity research-and-trading system instrumented end-to-end. Repo and S3 names use the underlying project codename `alpha-engine`.

[![Part of Crucible](https://img.shields.io/badge/Part_of-Crucible-1a73e8?style=flat-square)](https://nousergon.ai)
[![LangGraph](https://img.shields.io/badge/LangGraph-1C3D5A?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![Anthropic Claude](https://img.shields.io/badge/Anthropic_Claude-1a73e8?style=flat-square)](https://www.anthropic.com/)

Multi-agent investment-research pipeline. Six sector teams, a CIO, and a macro economist scan the S&P 500+400 weekly, maintain rolling investment theses, and emit `signals.json` for the rest of the system. Built on LangGraph with Anthropic Claude (Haiku per-team, Sonnet for synthesis).

> System overview, Step Function orchestration, and module relationships live in [`nousergon-docs`](https://github.com/nousergon/nousergon-docs). Code tour and key files live in [`OVERVIEW.md`](OVERVIEW.md).

## What this does

- **Six sector teams** (Tech, Healthcare, Financials, Industrials, Consumer, Defensives) run in parallel via LangGraph `Send()` fan-out. Each team: quant ReAct → qual ReAct (with RAG retrieval over SEC filings + earnings + theses) → peer review → 2–3 ranked recommendations + thesis update.
- **Macro economist** runs in parallel with a reflection loop, producing market regime + per-sector ratings that scale recommendations downstream.
- **CIO** evaluates every recommendation in a single Sonnet batch call against a 4-dimension rubric and gates new entrants per a configurable cap.
- **LLM-as-judge layer** scores agent outputs at key stages against rubric prompts. Every decision is captured to S3 with prompt metadata + cost telemetry for replay and audit.

## Phase 2 measurement contribution

This is where every agent decision in the system happens. Each one is captured as a structured artifact — prompt id + version + hash, full prompt context, input snapshot, agent output, and cost — replayable, auditable, and attributable to a specific prompt revision. The LLM-as-judge layer scores agent quality at key stages against rubric prompts. Together these are the substrate that lets Phase 3 measure whether prompt or model changes actually improve agent quality.

## Architecture

```mermaid
flowchart LR
    Data[Data + RAG<br/>universe · macro · filings] --> Teams[6 sector teams<br/>quant → qual → peer review]
    Data --> Macro[Macro economist<br/>regime + sector ratings]
    Teams --> CIO[CIO synthesis<br/>Sonnet · 4-dim rubric<br/>entrant gate]
    Macro --> CIO
    CIO --> Out[signals.json<br/>thesis history<br/>decision artifacts]
```

Decision-artifact capture wraps every LLM call site via `LoadedPrompt` (frontmatter-versioned prompts, sha256 body hash) and a `track_llm_cost` ContextVar accumulator that stamps token counts + cost on each invocation.

## Configuration

This repo is **public**. Agent prompts, scoring weights, universe configuration, and proprietary scoring formulas are gitignored locally and stored in the private [`alpha-engine-config`](https://github.com/nousergon/alpha-engine-config) repo. Architecture and approach are public; specific values are private.

## Development & testing

**What this project is.** The `crucible-research` multi-agent investment-research pipeline: six sector teams, a CIO, and a macro economist that scan the S&P 500+400 weekly and emit `signals.json` for the rest of the Crucible system.

**Why it exists.** Every agent decision in the Crucible system originates here. Capturing each one — with prompt/version metadata, cost telemetry, and replayable inputs — is the substrate that lets later phases measure whether prompt or model changes actually improve agent quality.

**How to run it.** Install the pinned dependencies into a local virtualenv, provide the private configuration described in [Configuration](#configuration), then launch the pipeline entrypoint:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .
python -m crucible_research.main        # runs the six-team + CIO pipeline
```

**How to test it.** Run the unit suite, then the same coverage-measuring command CI uses from the repository root:

```bash
pytest tests/ -v
pytest tests/ -v --cov=. --cov-report=term-missing --cov-fail-under=0
```

Coverage is measured across the whole repository source tree (`--cov=.`), a single floor is enforced from `pyproject.toml`, and the omissions list is pinned and justified in `tests/test_coverage_scope.py`.

**Where deeper documentation lives.** System overview, Step Function orchestration, and module relationships live in [`nousergon-docs`](https://github.com/nousergon/nousergon-docs); the in-repo code tour and key files live in [`OVERVIEW.md`](OVERVIEW.md).

## Sister repos

| Module | Repo |
|---|---|
| Executor | [`crucible-executor`](https://github.com/nousergon/crucible-executor) |
| Data | [`nousergon-data`](https://github.com/nousergon/nousergon-data) |
| Predictor | [`crucible-predictor`](https://github.com/nousergon/crucible-predictor) |
| Backtester | [`crucible-backtester`](https://github.com/nousergon/crucible-backtester) |
| Dashboard | [`crucible-dashboard`](https://github.com/nousergon/crucible-dashboard) |
| Library | [`nousergon-lib`](https://github.com/nousergon/nousergon-lib) |
| Docs | [`nousergon-docs`](https://github.com/nousergon/nousergon-docs) |

## License

AGPL-3.0-only — see [LICENSE](LICENSE). Commercial licenses available — contact brian@nousergon.ai.
