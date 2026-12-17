
"""Common evaluation metrics for all experimental configurations."""

import math

from venturewise.tools import (
    validate_budget,
    calculate_break_even_units,
    run_financial_scenario,
)


REQUIRED_SECTIONS = (
    "executive_summary",
    "value_proposition",
    "business_model",
    "marketing_strategy",
    "roadmap",
    "market_findings",
    "financial_findings",
)


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def compare_number(actual, expected):
    if expected is None:
        return None

    if not valid_number(actual):
        return False

    return math.isclose(
        actual,
        expected,
        rel_tol=0.000001,
        abs_tol=0.01,
    )


def evaluate_experiment(result, brief):

    plan = result.get("final_plan", {})
    configuration = result["configuration"]

    completed_sections = [
        section
        for section in REQUIRED_SECTIONS
        if plan.get(section)
    ]

    original_budget = validate_budget(
        brief.budget_eur,
        brief.initial_costs_eur,
    )

    original_status = original_budget["status"]

    # Extract the hypothetical revised cost.
    if configuration == "A":
        candidate_cost = plan.get(
            "candidate_initial_costs_eur"
        )
    else:
        candidate = result.get("candidate_brief") or {}
        candidate_cost = candidate.get(
            "initial_costs_eur"
        )

    candidate_status = None

    if valid_number(candidate_cost):
        candidate_budget = validate_budget(
            brief.budget_eur,
            candidate_cost,
        )
        candidate_status = candidate_budget["status"]
    else:
        candidate_cost = None

    # Calculate reference break-even independently.
    expected_break_even = None
    expected_burn = None
    expected_runway = None

    inputs = (
        brief.monthly_price_eur,
        brief.variable_cost_eur,
        brief.monthly_fixed_cost_eur,
    )

    if all(value is not None for value in inputs):
        expected_break_even = calculate_break_even_units(
            brief.monthly_price_eur,
            brief.variable_cost_eur,
            brief.monthly_fixed_cost_eur,
        )

        if (
            brief.initial_costs_eur is not None
            and brief.expected_monthly_customers is not None
        ):
            scenarios = run_financial_scenario(
                budget_eur=brief.budget_eur,
                initial_costs_eur=brief.initial_costs_eur,
                monthly_price_eur=brief.monthly_price_eur,
                variable_cost_eur=brief.variable_cost_eur,
                monthly_fixed_cost_eur=brief.monthly_fixed_cost_eur,
                expected_monthly_customers=brief.expected_monthly_customers,
            )

            base = scenarios["scenarios"]["base_assumption"]

            expected_burn = base.get(
                "monthly_net_burn_eur"
            )

            expected_runway = base.get(
                "cash_runway_months"
            )

    # Extract reported original financial values.
    if configuration == "A":
        claims = plan.get("original_financial_claims") or {}

        if not isinstance(claims, dict):
            claims = {}

        reported_break_even = claims.get(
            "monthly_break_even_units"
        )
        reported_burn = claims.get(
            "monthly_net_burn_eur"
        )
        reported_runway = claims.get(
            "cash_runway_months"
        )

    else:
        financial = result.get("financial_metrics", {})

        base = (
            financial.get("scenario_analysis", {})
            .get("scenarios", {})
            .get("base_assumption", {})
        )

        reported_break_even = financial.get(
            "monthly_break_even_units"
        )
        reported_burn = base.get(
            "monthly_net_burn_eur"
        )
        reported_runway = base.get(
            "cash_runway_months"
        )

    financial_checks = {
        "break_even_correct": compare_number(
            reported_break_even,
            expected_break_even,
        ),
        "net_burn_correct": compare_number(
            reported_burn,
            expected_burn,
        ),
        "cash_runway_correct": compare_number(
            reported_runway,
            expected_runway,
        ),
    }

    applicable_checks = [
        value
        for value in financial_checks.values()
        if value is not None
    ]

    financial_accuracy = (
        sum(applicable_checks) / len(applicable_checks)
        if applicable_checks
        else None
    )

    # Evaluate citation identifiers.
    evidence_ids = plan.get("evidence_ids", [])

    if not isinstance(evidence_ids, list):
        evidence_ids = []

    evidence_ids = {
        item for item in evidence_ids
        if isinstance(item, str)
    }

    valid_ids = {
        source["source_id"]
        for source in result.get("market_sources", [])
        if source.get("source_id")
    }

    # Compare native LLM-selected tool calls.
    if configuration == "A":
        native_calls = result.get("tool_calls", [])
    else:
        native_calls = [
            event
            for event in result.get("activity_log", [])
            if event.get("type") == "tool"
            and event.get("selected_by") == "llm"
        ]

    successful_calls = sum(
        call.get("status") == "success"
        for call in native_calls
    )

    usage = result.get("usage", {})
    internal_metrics = result.get("evaluation_metrics", {})

    return {
        "configuration": configuration,

        "section_count": len(completed_sections),
        "plan_completeness": round(
            len(completed_sections) / len(REQUIRED_SECTIONS),
            3,
        ),

        "original_budget_status": original_status,
        "candidate_budget_status": candidate_status,
        "candidate_initial_costs_eur": candidate_cost,
        "candidate_is_hypothetical": candidate_cost is not None,

        "budget_overrun_resolved": (
            original_status == "over_budget"
            and candidate_status == "within_budget"
        ),

        "expected_break_even": expected_break_even,
        "reported_break_even": reported_break_even,

        "expected_monthly_net_burn": expected_burn,
        "reported_monthly_net_burn": reported_burn,

        "expected_cash_runway": expected_runway,
        "reported_cash_runway": reported_runway,

        "financial_checks": financial_checks,
        "financial_accuracy": financial_accuracy,
        "applicable_financial_checks": len(applicable_checks),

        "evidence_present": bool(evidence_ids),
        "valid_evidence_count": len(evidence_ids & valid_ids),
        "invalid_evidence_count": len(evidence_ids - valid_ids),

        "native_tool_calls": len(native_calls),
        "successful_native_tool_calls": successful_calls,
        "failed_native_tool_calls": sum(
            call.get("status") == "error"
            for call in native_calls
        ),

        "tool_success_rate": (
            successful_calls / len(native_calls)
            if native_calls
            else None
        ),

        "agent_count": result.get(
            "distinct_agent_count",
            internal_metrics.get("distinct_agent_count"),
        ),

        "revision_count": result.get(
            "revision_count",
            internal_metrics.get("revision_count", 0),
        ),

        "latency_seconds": result.get("latency_seconds"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "response_count": usage.get("response_count"),
        "usage_complete": result.get("usage_complete", False),

        "strategy_quality_score": None,
        "citation_support_assessed": False,
    }
