"""Single-agent baseline for experimental comparison."""

import json
from dataclasses import asdict

from venturewise.models import StartupBrief
from venturewise.lehmus import LehmusClient
from venturewise.tools import get_financial_tools


def run_baseline(
    brief: StartupBrief,
    client: LehmusClient,
) -> dict:

    tools, handlers = get_financial_tools()

    prompt = f"""
You are a startup business planning assistant.

Create a business strategy for the following startup:

{json.dumps(asdict(brief), indent=2)}

Use the available financial tools to evaluate the
budget, break-even point and financial feasibility.

Evaluate the original supplied financial assumptions first.
You may propose hypothetical alternative business strategies
to address budget overruns or financial risks.
Clearly separate original inputs from hypothetical alternatives.
Use financial tools to evaluate any proposed revised costs.
Do not present hypothetical costs as verified facts.
Do not invent market statistics or customer demand.
Clearly identify unsupported assumptions and risks.
Monthly net burn must be non-negative.
Calculate net burn as max(0, expenses minus revenue).
Do not invent missing financial inputs.

Return a JSON object containing:

- executive_summary
- value_proposition
- business_model
- marketing_strategy
- roadmap
- market_findings
- financial_findings
- assumptions
- risk_notes
- unresolved_issues
- evidence_ids

Use strings for the first four fields and lists
for the remaining fields.
Also include these additional fields:

- original_financial_claims
- candidate_initial_costs_eur

The original_financial_claims field must be an object
containing these numeric fields:

- monthly_break_even_units
- monthly_net_burn_eur
- cash_runway_months

Use null when a calculation is unavailable or undefined.

The candidate_initial_costs_eur field must contain the
hypothetical revised initial cost, or null if no
alternative initial cost is proposed.

Keep all other financial inputs unchanged when evaluating
an alternative initial cost.
There is no external research knowledge available.
Do not invent evidence IDs.

Return only valid JSON.
"""

    result = client.run_with_tools(
        prompt=prompt,
        tools=tools,
        handlers=handlers,
        max_rounds=3,
    )

    text = result["text"].strip()

    if text.startswith("```"):
        text = text.removeprefix("```json")
        text = text.removeprefix("```")
        text = text.removesuffix("```").strip()

    plan = json.loads(text)

    if not isinstance(plan, dict):
        raise ValueError("Expected a JSON business plan.")
    if isinstance(plan.get("roadmap"), str):
        plan["roadmap"] = [plan["roadmap"]]
    return {
        "configuration": "A",
        "brief": asdict(brief),
        "final_plan": plan,
        "tool_calls": result["tool_calls"],
        "usage": result["usage"],
        "latency_seconds": result["latency_seconds"],
        "rounds": result["rounds"],
        "distinct_agent_count": 1,
        "revision_count": 0,
    }
