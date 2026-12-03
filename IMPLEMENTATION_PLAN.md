# VentureWise implementation plan

## Product and course requirements

VentureWise turns a startup idea, market, and budget into a cautious, evidence-aware business-plan draft. The final system needs at least three agents, a multi-agent orchestration pattern, an executable tool call, fresh code, and a clean run. The proposal's target MVP is four roles (Supervisor/Strategy, Market Intelligence, Financial Planning, Critical Evaluation), shared structured state, curated RAG, deterministic checks, bounded reflection, a small Streamlit UI, and a single-agent baseline.

**Quality rule:** never present mock output or an unsupported market claim as research. Keep sourced evidence, user-provided inputs, and assumptions visibly separate; return unresolved issues when evidence or feasibility is missing.

## Member 1 ownership (your workstream)

Own the Supervisor and Business Strategy workflow, agent/state contracts, dynamic specialist routing, bounded reflection, Lehmus integration, activity log, and minimal dashboard shell. Start against mock specialists and integrate incrementally. Do not implement Member 2's ingestion/vector store or Member 3's financial/critic logic beyond agreed interfaces and mocks.

## Compressed delivery sequence (priority order, not day estimates)

1. **Get a reproducible demo working.** Install `requirements.txt`; run the offline CLI, Streamlit UI, and unit tests. Use mock mode first so the demo does not depend on network access.
2. **Use permitted evidence.** Add a small, dated corpus for one industry under `knowledge/`, retaining source metadata. Review each retrieved passage and citation. The current retriever is lexical; embeddings and live web search are intentionally deferred.
3. **Smoke-test live inference.** On the University network/VPN, set a private `LEHMUS_API_KEY` and run the CLI with `--provider lehmus`. Verify the model ID, endpoint response format, output quality, and provider warnings; keep the offline mode available as fallback. Never put keys in source, docs, logs, or Git.
4. **Integrate teammates' components.** Keep the agreed `StartupBrief`, `VentureState`, `SpecialistResult`, evidence IDs, and issue-code interface. Replace one mock at a time and preserve deterministic financial checks.
5. **Do the required evaluation and submission artifacts.** Compare single-agent, multi-agent without RAG/reflection, and full configuration on the same 10–15 cases and resource limits. Record tool calls, latency, and token counts only when available. Finish the report, agent table, demo, and clean-environment run.

## Minimal shared contract

- **Input:** idea, industry, target market, budget, optional explicitly supplied cost/pricing assumptions.
- **Specialist call:** structured input + task; structured findings, assumptions, evidence references, metrics, and issue codes back. Specialists do not mutate global state; the Supervisor owns state updates.
- **State:** brief, market findings/evidence IDs, financial metrics, assumptions, critic issue codes, revision history, activity events, final draft.
- **Routing:** call specialists only for missing sections or critic issue codes. Re-run only the relevant specialist. Stop when clear, at the agreed retry limit, or sooner if feedback is unchanged.
- **Tool boundary:** deterministic Python functions own numerical checks; agents may request and explain them but must not invent their results.

## Token/time budget without cutting quality

- Use one shared model choice and short role prompts; avoid repeating the whole conversation by passing only the brief plus relevant state slice to each specialist.
- Keep specialist outputs schema-bound and concise; retrieve only a few relevant passages and include source IDs rather than copying the corpus into prompts.
- Route conditionally, skip completed agents, and stop on unchanged critique. Keep reflection to two rounds maximum for the MVP.
- Cache/reuse the same fixtures and evidence during evaluation. Record token counts if the provider exposes them; otherwise report that limitation instead of estimating.
- Defer live web search, multiple industries, elaborate charts, model training, and persistent memory until the vertical slice passes.

## Acceptance checks

- Three or more distinct agents run under an explicit orchestration pattern; specialist calls and tool calls appear in the activity log.
- Supervisor routes based on missing data/critic findings, updates shared state, and never exceeds the configured revision cap.
- Financial checks are deterministic and tested, including missing values, over-budget input, zero/negative contribution margin, and rounding.
- Unsupported market information stays marked as missing/assumption; the final output includes unresolved issues.
- `python -m unittest discover -s tests` and a documented CLI example pass in a clean Python environment without secrets or network access.
- Before submission, show the live workflow on the University network, verify source citations manually, and explain evaluation limitations. The LangGraph framework is now the actual Supervisor orchestration layer.

## Current status and decisions pending

Implemented: LangGraph Supervisor with bounded conditional revision; offline and opt-in Lehmus provider paths; lexical retrieval for local text/Markdown with validated source IDs; deterministic budget/break-even checks; critic feedback; a Streamlit dashboard; CLI; and offline tests. The Lehmus contract is implemented but still needs a real University-network smoke test. Remaining high-priority work: add/review the selected industry's sources, integrate teammate agents, run evaluation baselines, and finish report/presentation artifacts. Embeddings and live web search are deferred to protect the deadline. The previously exposed credential was removed from `Requirements.txt`; rotate/revoke it if it was active and keep any replacement only in the ignored local `.env`.