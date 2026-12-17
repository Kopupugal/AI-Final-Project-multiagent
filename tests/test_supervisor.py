import unittest
import tempfile
from pathlib import Path

from venturewise.models import StartupBrief
from venturewise.supervisor import Supervisor


class SupervisorTests(unittest.TestCase):
    def make_brief(self, **overrides: float) -> StartupBrief:
        values = {
            "idea": "Student subscription app",
            "industry": "Education technology",
            "target_market": "University students in Finland",
            "budget_eur": 10_000,
            "initial_costs_eur": 8_000,
            "monthly_price_eur": 10,
            "variable_cost_eur": 2,
            "monthly_fixed_cost_eur": 1_000,
        }
        values.update(overrides)
        return StartupBrief(**values)

    def test_run_routes_agents_calls_tool_and_keeps_mock_limitations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state = Supervisor(
                max_revisions=2,
                knowledge_dir=temp_dir,
            ).run(self.make_brief())

        self.assertIn("market_evidence_missing", state.critic_feedback)
        self.assertTrue(any(event.get("type") == "tool" for event in state.activity_log))
        self.assertLessEqual(len(state.revision_history), 2)
        self.assertEqual(state.final_plan["status"], "needs_review")
        self.assertIn("market facts remain unverified", state.market_findings[0])
        self.assertEqual(len(state.assumptions), len(set(state.assumptions)))
        self.assertIn("Monthly break-even units were calculated", state.financial_findings[1])

    def test_curated_source_is_retrieved_and_cited_in_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "research.md").write_text(
                "# Student app research\n\n" +
                "Finnish university students report interest in student subscription apps.\n\n" +
                "Source: example interview notes; 2026-01-15.",
                encoding="utf-8",
            )
            state = Supervisor(max_revisions=1, knowledge_dir=temp_dir).run(self.make_brief())

        self.assertTrue(state.market_evidence_ids)
        self.assertEqual(state.final_plan["evidence_ids"], state.market_evidence_ids)
        self.assertTrue(state.market_sources[0]["source"].endswith("research.md"))
        self.assertNotIn("market_evidence_missing", state.critic_feedback)
        self.assertTrue(state.evaluation_metrics["evidence_citations_valid"])
        self.assertEqual(state.evaluation_metrics["distinct_agent_count"], 4)

    def test_explicit_customer_assumption_adds_scenario_tool_and_metrics(self) -> None:
        state = Supervisor(max_revisions=1).run(
            self.make_brief(expected_monthly_customers=100)
        )
        self.assertIn("scenario_analysis", state.financial_metrics)
        self.assertTrue(any(
            event.get("tool") == "run_financial_scenario"
            for event in state.activity_log
        ))
        self.assertEqual(state.evaluation_metrics["financial_sensitivity_case_count"], 3)
        self.assertEqual(state.final_plan["evaluation_metrics"], state.evaluation_metrics)

    def test_budget_overrun_routes_financial_revision(self) -> None:
        state = Supervisor(max_revisions=1).run(self.make_brief(initial_costs_eur=12_000))

        revision_requests = [
            event for event in state.activity_log
            if event.get("action") == "request_revision"
        ]
        self.assertTrue(revision_requests)
        self.assertIn("financial_planning", revision_requests[0]["delegated_to"])
        self.assertIn("budget_overrun", state.critic_feedback)

    def test_revision_limit_zero_skips_reflection(self) -> None:
        state = Supervisor(max_revisions=0).run(self.make_brief())
        self.assertEqual(state.revision_history, [])

    def test_brief_rejects_negative_budget(self) -> None:
        with self.assertRaises(ValueError):
            self.make_brief(budget_eur=-1)


if __name__ == "__main__":
    unittest.main()