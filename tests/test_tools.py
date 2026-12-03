import unittest

from venturewise.tools import calculate_break_even_units, validate_budget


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


if __name__ == "__main__":
    unittest.main()