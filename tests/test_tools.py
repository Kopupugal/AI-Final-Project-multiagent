import unittest

from venturewise.tools import (
    calculate_break_even_units,
    calculate_cash_runway,
    calculate_monthly_revenue,
    run_financial_scenario,
    validate_budget,
    validate_evidence_ids,
)


class FinancialToolTests(unittest.TestCase):
    def test_budget_check_reports_headroom_and_overrun(self) -> None:
        self.assertEqual(validate_budget(1000, 750)["headroom_eur"], 250)
        self.assertEqual(validate_budget(1000, 1200)["status"], "over_budget")

    def test_missing_cost_is_not_assumed(self) -> None:
        result = validate_budget(1000, None)
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["headroom_eur"])

    def test_break_even_rounds_up(self) -> None:
        self.assertEqual(calculate_break_even_units(10, 2, 1001), 126)

    def test_non_positive_contribution_has_no_finite_break_even(self) -> None:
        self.assertIsNone(calculate_break_even_units(5, 5, 100))
        self.assertIsNone(calculate_break_even_units(4, 5, 100))

    def test_zero_fixed_cost_has_zero_break_even(self) -> None:
        self.assertEqual(calculate_break_even_units(10, 2, 0), 0)

    def test_revenue_and_cash_runway_use_explicit_inputs(self) -> None:
        self.assertEqual(calculate_monthly_revenue(10, 100), 1000)
        self.assertEqual(calculate_cash_runway(8000, 200), 40)
        self.assertIsNone(calculate_cash_runway(8000, 0))

    def test_scenario_returns_sensitivities_not_unlabelled_forecasts(self) -> None:
        result = run_financial_scenario(
            budget_eur=10000,
            initial_costs_eur=2000,
            monthly_price_eur=10,
            variable_cost_eur=2,
            monthly_fixed_cost_eur=1000,
            expected_monthly_customers=100,
        )
        self.assertEqual(result["scenario_type"], "sensitivity_analysis_not_a_demand_forecast")
        self.assertEqual(result["scenarios"]["base_assumption"]["cash_runway_months"], 40)
        self.assertEqual(result["scenarios"]["upside_sensitivity"]["monthly_customers"], 150)

    def test_evidence_validator_rejects_unknown_ids(self) -> None:
        result = validate_evidence_ids(["src-a", "src-fake"], {"src-a"})
        self.assertEqual(result["valid_ids"], ["src-a"])
        self.assertEqual(result["invalid_ids"], ["src-fake"])
        self.assertFalse(result["all_valid"])


if __name__ == "__main__":
    unittest.main()