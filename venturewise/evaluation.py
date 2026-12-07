"""Deterministic run metrics for repeatable project evaluation."""

from typing import Any

from venturewise.models import VentureState
from venturewise.tools import validate_evidence_ids


def evaluate_run(state: VentureState) -> dict[str, Any]:
    """Measure output coverage and guardrail activity without grading strategy quality."""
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
        if plan.get(section) and (not isinstance(plan[section], list) or len(plan[section]) > 0)
    ]
    valid_source_ids = {source.get("source_id", "") for source in state.market_sources}
    citations = validate_evidence_ids(plan.get("evidence_ids", []), valid_source_ids)
    budget = state.financial_metrics.get("budget", {}).get("status", "unknown")
    tool_calls = [event for event in state.activity_log if event.get("type") == "tool"]
    agents = {
        event.get("agent") for event in state.activity_log
        if event.get("type") == "agent" and event.get("agent")
    }
    scenarios = state.financial_metrics.get("scenario_analysis", {}).get("scenarios", {})
    return {
        "required_sections_complete": round(len(completed) / len(required_sections), 3),
        "completed_sections": completed,
        "section_count": len(required_sections),
        "evidence_citations_valid": citations["all_valid"],
        "evidence_present": bool(plan.get("evidence_ids")),
        "valid_evidence_ids": citations["valid_ids"],
        "invalid_evidence_ids": citations["invalid_ids"],
        "budget_compliance": (
            True if budget == "within_budget"
            else False if budget == "over_budget"
            else None
        ),
        "financial_tool_call_count": len(tool_calls),
        "distinct_agent_count": len(agents),
        "revision_count": len(state.revision_history),
        "unresolved_issue_count": len(state.critic_feedback),
        "financial_sensitivity_case_count": len(scenarios),
        "strategy_quality_assessed": False,
    }