"""Deterministic tools. Keep calculations out of language-model reasoning."""

from math import ceil, isfinite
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