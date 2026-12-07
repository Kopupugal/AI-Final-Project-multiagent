# VentureWise

VentureWise turns a startup idea, target market, and budget into an evidence-aware business-plan draft. A **LangGraph Supervisor** coordinates Market Intelligence (Member 2 baseline), Financial Planning and Critical Evaluation (Member 3 baseline), then Business Strategy synthesis (Member 1). It logs agent/tool activity, checks finances with deterministic Python tools, and bounds its reflection loop.

> Market output is evidence-backed only when it cites a retrieved source ID from `knowledge/`. The built-in chunked BM25-like retriever is lexical search—not embeddings—and an LLM response is not proof of market demand. Financial low/base/upside cases are sensitivities, not demand forecasts. Missing evidence, assumptions, and budget failures remain visible in the final plan.

## 1. Install

Requires Python 3.10+ and a terminal. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Installable Python packages are listed in `requirements-dev.txt` (kept separate from the assignment brief to avoid a filename-case collision on macOS).

## 2. Run offline (no API key needed)

```sh
python -m venturewise \
  --idea "Student subscription app" \
  --industry "Education technology" \
  --target-market "University students in Finland" \
  --budget-eur 10000 \
  --initial-costs-eur 8000 \
  --monthly-price-eur 10 \
  --variable-cost-eur 2 \
  --monthly-fixed-cost-eur 1000 \
  --expected-monthly-customers 100
```

The command prints the complete JSON state: final draft, cited source IDs, financial metrics, evaluation metrics, unresolved issues, revision history, and agent/tool activity. Mock mode is repeatable and performs no network calls. `--expected-monthly-customers` is an optional user assumption; without it, no revenue/cash-runway sensitivity is produced. All options are listed by `python -m venturewise --help`.

## 3. Add source material (recommended)

Add relevant `.txt` or `.md` documents to `knowledge/`. Prefer reliable, dated sources (for example Statistics Finland, Eurostat, Business Finland, or official competitor/customer research); retain source URL/date in the document. The retriever chunks long paragraphs (with overlap), ranks passages lexically, and returns document path, title, URL/date, passage, and a stable `src-...` ID. Review retrieved passages before relying on conclusions. Unsupported statements must remain assumptions.

Example document:

```text
# Source title
URL: https://example.org/report
Published: 2026-01-15

Add a short, permitted excerpt or your own notes, with the source and date.
```

Do not add private, copyrighted, or confidential material unless you have permission to use it.

## 4. Run with Lehmus

Lehmus is accessible only on the University network or VPN. Copy `.env.example` to `.env`, replace the placeholder locally, and keep `.env` private (it is git-ignored):

```sh
cp .env.example .env
```

Alternatively export the key in your shell. Then explicitly select the live provider:

```sh
python -m venturewise --provider lehmus \
  --idea "Student subscription app" \
  --industry "Education technology" \
  --target-market "University students in Finland" \
  --budget-eur 10000 --initial-costs-eur 8000 \
  --monthly-price-eur 10 --variable-cost-eur 2 --monthly-fixed-cost-eur 1000
```

Optional settings: `LEHMUS_ENDPOINT` defaults to the University `/v1/responses` endpoint; `LEHMUS_MODEL` defaults to `jwwqblcgkizlhxjjbkcp` (Gemma 4 31B). Live calls are made for market analysis, critical review, and strategy synthesis. Financial arithmetic is always performed locally. Provider/network failures appear in `warnings`; deterministic checks and fallback output remain available. Never put a key in source, shell history, screenshots, or Git.

## 5. Use the dashboard

```sh
streamlit run app.py
```

Enter the brief (including your own expected monthly customer assumption), optionally add text/Markdown evidence files, choose offline mock or Lehmus, and select **Generate plan**. The page shows the plan, financial sensitivities, evidence references, deterministic evaluation metrics, unresolved issues, activity log, and a JSON download. Selecting Lehmus requires the setup in section 4.

## 6. Tests and project map

```sh
python -m unittest discover -s tests -v
```

- `venturewise/supervisor.py` — LangGraph routing, shared-state ownership, and reflection cap.
- `venturewise/agents.py` — Market, deterministic Finance, and Critical Evaluation specialists.
- `venturewise/retrieval.py` — document chunking, lexical ranking, and source metadata.
- `venturewise/evaluation.py` — deterministic run-quality and guardrail metrics.
- `venturewise/lehmus.py` — Responses API client and local `.env` loading.
- `venturewise/tools.py` — budget validation and break-even calculations.
- `app.py` — Streamlit interface.
- `IMPLEMENTATION_PLAN.md` — team scope, remaining milestones, and evaluation approach.

This is a course MVP, not financial or investment advice. It does not independently verify sources, fetch live web data, provide embedding-based retrieval, or prove that a business is viable. See `IMPLEMENTATION_PLAN.md` for remaining multi-configuration evaluation/report deliverables and clear boundaries for future teammate enhancements.
