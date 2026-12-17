"""Deterministic tools. Keep calculations out of language-model reasoning."""

from math import ceil, floor, isfinite
from typing import Any


def validate_budget(budget_eur: float, initial_costs_eur: float | None) -> dict[str, Any]:
    """Compare supplied initial costs with the budget; missing costs stay unknown."""
    if not isfinite(budget_eur) or budget_eur < 0:
        raise ValueError("budget_eur must be finite and non-negative")
    if initial_costs_eur is None:
        return {"status": "unknown", "budget_eur": budget_eur, "initial_costs_eur": None,
                "headroom_eur": None}
    if not isfinite(initial_costs_eur) or initial_costs_eur < 0:
        raise ValueError("initial_costs_eur must be finite and non-negative")

    headroom = budget_eur - initial_costs_eur
    return {
        "status": "over_budget" if headroom < 0 else "within_budget",
        "budget_eur": budget_eur,
        "initial_costs_eur": initial_costs_eur,
        "headroom_eur": headroom,
    }


def calculate_break_even_units(
    monthly_price_eur: float,
    variable_cost_eur: float,
    monthly_fixed_cost_eur: float,
) -> int | None:
    """Return monthly operating break-even units, or None if margin is non-positive."""
    values = (monthly_price_eur, variable_cost_eur, monthly_fixed_cost_eur)
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("prices and costs must be finite and non-negative")

    contribution = monthly_price_eur - variable_cost_eur
    if contribution <= 0:
        return None
    if monthly_fixed_cost_eur == 0:
        return 0
    return ceil(monthly_fixed_cost_eur / contribution)


def calculate_monthly_revenue(monthly_price_eur: float, customer_count: int) -> float:
    """Calculate revenue from explicit user-supplied price and customer count."""
    if not isfinite(monthly_price_eur) or monthly_price_eur < 0:
        raise ValueError("monthly_price_eur must be finite and non-negative")
    if not isinstance(customer_count, int) or isinstance(customer_count, bool) or customer_count < 0:
        raise ValueError("customer_count must be a non-negative integer")
    return monthly_price_eur * customer_count


def calculate_cash_runway(available_cash_eur: float, monthly_net_burn_eur: float) -> int | None:
    """Return full months until cash depletion; None means no positive burn is present."""
    if any(not isfinite(value) or value < 0 for value in (available_cash_eur, monthly_net_burn_eur)):
        raise ValueError("cash and monthly burn must be finite and non-negative")
    if monthly_net_burn_eur == 0:
        return None
    return floor(available_cash_eur / monthly_net_burn_eur)


def run_financial_scenario(
    *,
    budget_eur: float,
    initial_costs_eur: float | None,
    monthly_price_eur: float,
    variable_cost_eur: float,
    monthly_fixed_cost_eur: float,
    expected_monthly_customers: int,
) -> dict[str, Any]:
    """Return low/base/high customer-count sensitivities, not probabilistic forecasts."""
    if not isfinite(budget_eur) or budget_eur < 0:
        raise ValueError("budget_eur must be finite and non-negative")
    if initial_costs_eur is not None and (
        not isfinite(initial_costs_eur) or initial_costs_eur < 0
    ):
        raise ValueError("initial_costs_eur must be finite and non-negative")
    if not isinstance(expected_monthly_customers, int) or isinstance(expected_monthly_customers, bool) or expected_monthly_customers < 0:
        raise ValueError("expected_monthly_customers must be a non-negative integer")
    # Reuse the unit-economics validation even though the scenario uses more inputs.
    calculate_break_even_units(monthly_price_eur, variable_cost_eur, monthly_fixed_cost_eur)

    budget_check = validate_budget(budget_eur, initial_costs_eur)
    opening_cash = (
        max(0.0, budget_eur - initial_costs_eur)
        if initial_costs_eur is not None
        else None
    )
    customer_scenarios = {
        "conservative_sensitivity": floor(expected_monthly_customers * 0.5),
        "base_assumption": expected_monthly_customers,
        "upside_sensitivity": ceil(expected_monthly_customers * 1.5),
    }
    scenarios = {}
    for label, customers in customer_scenarios.items():
        revenue = calculate_monthly_revenue(monthly_price_eur, customers)
        variable_costs = variable_cost_eur * customers
        net_burn = max(0.0, monthly_fixed_cost_eur + variable_costs - revenue)
        scenarios[label] = {
            "monthly_customers": customers,
            "monthly_revenue_eur": revenue,
            "monthly_variable_costs_eur": variable_costs,
            "monthly_fixed_costs_eur": monthly_fixed_cost_eur,
            "monthly_net_burn_eur": net_burn,
            "cash_runway_months": (
                calculate_cash_runway(opening_cash, net_burn)
                if opening_cash is not None else None
            ),
            "cash_flow_status": (
                "runway_unknown_initial_costs_missing" if opening_cash is None
                else "burning_cash" if net_burn > 0
                else "non_negative_cash_flow"
            ),
        }
    return {
        "budget": budget_check,
        "opening_cash_after_initial_costs_eur": opening_cash,
        "scenario_type": "sensitivity_analysis_not_a_demand_forecast",
        "customer_count_basis": "base is user-provided; conservative/upside are 0.5x/1.5x sensitivity cases",
        "scenarios": scenarios,
    }


def validate_evidence_ids(candidate_ids: list[str], valid_ids: set[str]) -> dict[str, Any]:
    """Separate recognized source IDs from invented or stale references."""
    valid = list(dict.fromkeys(source_id for source_id in candidate_ids if source_id in valid_ids))
    invalid = list(dict.fromkeys(source_id for source_id in candidate_ids if source_id not in valid_ids))
    return {"valid_ids": valid, "invalid_ids": invalid, "all_valid": not invalid}




def create_tool_schema(name, description, properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def get_financial_tools():
    tools = [
        create_tool_schema(
            "validate_budget",
            "Check whether startup costs fit within the available budget.",
            {
                "budget_eur": {"type": "number"},
                "initial_costs_eur": {"type": ["number", "null"]},
            },
        ),
        create_tool_schema(
            "calculate_break_even",
            "Calculate the number of customers needed to break even.",
            {
                "monthly_price_eur": {"type": "number"},
                "variable_cost_eur": {"type": "number"},
                "monthly_fixed_cost_eur": {"type": "number"},
            },
        ),
        create_tool_schema(
            "calculate_revenue",
            "Calculate monthly revenue from price and customer count.",
            {
                "monthly_price_eur": {"type": "number"},
                "customer_count": {"type": "integer"},
            },
        ),
        create_tool_schema(
            "calculate_cash_runway",
            "Calculate how many full months the available cash will last.",
            {
                "available_cash_eur": {"type": "number"},
                "monthly_net_burn_eur": {"type": "number"},
            },
        ),
        create_tool_schema(
            "run_financial_scenario",
            "Compare conservative, base and upside financial scenarios.",
            {
                "budget_eur": {"type": "number"},
                "initial_costs_eur": {"type": ["number", "null"]},
                "monthly_price_eur": {"type": "number"},
                "variable_cost_eur": {"type": "number"},
                "monthly_fixed_cost_eur": {"type": "number"},
                "expected_monthly_customers": {"type": "integer"},
            },
        ),
    ]

    handlers = {
        "validate_budget": validate_budget,
        "calculate_break_even": calculate_break_even_units,
        "calculate_revenue": calculate_monthly_revenue,
        "calculate_cash_runway": calculate_cash_runway,
        "run_financial_scenario": run_financial_scenario,
    }

    return tools, handlers
