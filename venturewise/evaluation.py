
"""Deterministic metrics for evaluating VentureWise runs."""

from typing import Any

from venturewise.models import VentureState
from venturewise.tools import validate_evidence_ids


def budget_compliance(metrics):
    status = metrics.get("budget", {}).get("status")

    if status == "within_budget":
        return True

    if status == "over_budget":
        return False

    return None


def evaluate_run(state: VentureState) -> dict[str, Any]:

    plan = state.final_plan

    required_sections = (
        "executive_summary",
        "value_proposition",
        "business_model",
        "marketing_strategy",
        "roadmap",
        "market_findings",
        "financial_findings",
    )

    completed = [
        section for section in required_sections
        if plan.get(section)
    ]

    valid_source_ids = {
        source["source_id"]
        for source in state.market_sources
        if source.get("source_id")
    }

    citations = validate_evidence_ids(
        plan.get("evidence_ids", []),
        valid_source_ids,
    )

    original_metrics = state.financial_metrics
    candidate_metrics = state.candidate_financial_metrics

    original_compliance = budget_compliance(
        original_metrics
    )

    candidate_compliance = budget_compliance(
        candidate_metrics
    )

    active_metrics = (
        candidate_metrics
        if state.candidate_brief is not None
        else original_metrics
    )

    tool_calls = [
        event for event in state.activity_log
        if event.get("type") == "tool"
    ]

    financial_calls = [
        event for event in tool_calls
        if event.get("agent") == "financial_planning"
    ]

    retrieval_calls = [
        event for event in tool_calls
        if event.get("tool") == "retrieve_market_knowledge"
    ]

    llm_tool_calls = [
        event for event in tool_calls
        if event.get("selected_by") == "llm"
    ]

    successful_llm_calls = [
        event for event in llm_tool_calls
        if event.get("status") == "success"
    ]

    agents = {
        event["agent"]
        for event in state.activity_log
        if event.get("type") == "agent"
        and event.get("agent")
    }

    scenarios = active_metrics.get(
        "scenario_analysis", {}
    ).get("scenarios", {})

    base = scenarios.get("base_assumption", {})

    original_cost = state.brief.initial_costs_eur

    revised_cost = (
        state.candidate_brief.initial_costs_eur
        if state.candidate_brief is not None
        else None
    )

    cost_reduction = None

    if (
        original_cost is not None
        and revised_cost is not None
        and original_cost > 0
    ):
        cost_reduction = round(
            (original_cost - revised_cost)
            / original_cost * 100,
            2,
        )

    requested_issues = {
        issue
        for revision in state.revision_history
        for issue in revision.get("requested_for", [])
    }

    remaining_issues = set(state.critic_feedback)

    resolved_issues = requested_issues - remaining_issues

    return {
        "required_sections_complete": round(
            len(completed) / len(required_sections), 3
        ),
        "completed_sections": completed,
        "section_count": len(required_sections),

        "evidence_citations_valid": citations["all_valid"],
        "evidence_present": bool(citations["valid_ids"]),
        "valid_evidence_ids": citations["valid_ids"],
        "invalid_evidence_ids": citations["invalid_ids"],

        "budget_compliance": budget_compliance(active_metrics),
        "original_budget_compliance": original_compliance,
        "candidate_budget_compliance": candidate_compliance,

        "budget_overrun_resolved": (
            original_compliance is False
            and candidate_compliance is True
        ),

        "original_initial_costs_eur": original_cost,
        "candidate_initial_costs_eur": revised_cost,
        "initial_cost_reduction_percent": cost_reduction,

        "monthly_break_even_units": active_metrics.get(
            "monthly_break_even_units"
        ),

        "monthly_net_burn_eur": base.get(
            "monthly_net_burn_eur"
        ),

        "cash_runway_months": base.get(
            "cash_runway_months"
        ),

        "total_tool_call_count": len(tool_calls),
        "financial_tool_call_count": len(financial_calls),
        "retrieval_call_count": len(retrieval_calls),

        "llm_selected_tool_call_count": len(llm_tool_calls),
        "successful_llm_tool_call_count": len(
            successful_llm_calls
        ),

        "distinct_agent_count": len(agents),
        "revision_count": len(state.revision_history),

        "resolved_issues": sorted(resolved_issues),
        "unresolved_issues": sorted(remaining_issues),
        "unresolved_issue_count": len(remaining_issues),

        "financial_sensitivity_case_count": len(scenarios),
        "provider_warning_count": len(state.warnings),

        "candidate_is_hypothetical": (
            state.candidate_brief is not None
        ),

        "strategy_quality_assessed": False,
    }
