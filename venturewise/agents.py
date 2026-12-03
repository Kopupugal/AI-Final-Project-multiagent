"""Mock specialist agents used to build the Supervisor before team integration."""

from typing import Protocol

from venturewise.lehmus import LehmusClient, LehmusError
from venturewise.models import SpecialistResult, VentureState
from venturewise.retrieval import LocalRetriever, Passage
from venturewise.tools import calculate_break_even_units, validate_budget


class Specialist(Protocol):
    name: str

    def run(self, state: VentureState, task: str = "initial") -> SpecialistResult:
        """Return a structured result; only the Supervisor commits shared state."""


class MarketIntelligenceAgent:
    name = "market_intelligence"

    def __init__(
        self,
        client: LehmusClient | None = None,
        retriever: LocalRetriever | None = None,
    ) -> None:
        self.client = client
        self.retriever = retriever or LocalRetriever()

    def run(self, state: VentureState, task: str = "initial") -> SpecialistResult:
        brief = state.brief
        query = f"{brief.idea} {brief.industry} {brief.target_market} customer market competitors"
        passages = self.retriever.search(query)
        valid_ids = {passage.source_id for passage in passages}
        events = [{
            "type": "tool",
            "tool": "retrieve_market_knowledge",
            "agent": self.name,
            "result": {
                "matched_passages": len(passages),
                "source_ids": sorted(valid_ids),
                "sources": [
                    {"source_id": p.source_id, "title": p.title, "source": p.source}
                    for p in passages
                ],
            },
        }]

        if self.client:
            evidence_text = "\n".join(
                f"[{p.source_id}] {p.title} ({p.source}): {p.text}" for p in passages
            ) or "No source passages matched. Do not invent market facts."
            prompt = (
                "You are VentureWise Market Intelligence. Use only the passages below for factual claims. "
                "Separate sourced findings from assumptions and suggested research questions. "
                "Cite only the provided source IDs. Return JSON with string arrays findings, assumptions, "
                "and evidence_ids.\n"
                f"Startup brief: idea={brief.idea}; industry={brief.industry}; "
                f"target market={brief.target_market}.\nPassages:\n{evidence_text}"
            )
            try:
                answer = self.client.generate_json(prompt)
                findings = _string_list(answer.get("findings"))
                assumptions = _string_list(answer.get("assumptions"))
                evidence_ids = [
                    source_id for source_id in _string_list(answer.get("evidence_ids"))
                    if source_id in valid_ids
                ]
            except LehmusError as exc:
                events.append({"type": "provider_warning", "agent": self.name, "message": str(exc)})
                findings = _passage_findings(passages)
                assumptions = []
                evidence_ids = sorted(valid_ids)
        else:
            findings = _passage_findings(passages)
            assumptions = []
            evidence_ids = sorted(valid_ids)

        if not passages:
            findings = findings or [
                "No curated source passages matched; market facts remain unverified."
            ]
            assumptions.append(
                "Customer demand, market size, and competitor claims require sourced research."
            )

        return SpecialistResult(
            findings=findings,
            evidence_ids=evidence_ids,
            assumptions=assumptions,
            events=events,
        )


class FinancialPlanningAgent:
    name = "financial_planning"

    def run(self, state: VentureState, task: str = "initial") -> SpecialistResult:
        brief = state.brief
        budget_result = validate_budget(brief.budget_eur, brief.initial_costs_eur)
        events = [{
            "type": "tool",
            "tool": "validate_budget",
            "agent": self.name,
            "result": budget_result,
        }]

        metrics = {"budget": budget_result}
        if all(value is not None for value in (
            brief.monthly_price_eur,
            brief.variable_cost_eur,
            brief.monthly_fixed_cost_eur,
        )):
            break_even = calculate_break_even_units(
                brief.monthly_price_eur,
                brief.variable_cost_eur,
                brief.monthly_fixed_cost_eur,
            )
            metrics["monthly_break_even_units"] = break_even
            events.append({
                "type": "tool",
                "tool": "calculate_break_even_units",
                "agent": self.name,
                "result": break_even,
            })

        break_even_finding = (
            "Monthly break-even units were calculated from the supplied assumptions."
            if "monthly_break_even_units" in metrics
            else "Break-even not calculated; monthly price and cost assumptions are incomplete."
        )
        return SpecialistResult(
            findings=[f"Budget check: {budget_result['status']}.", break_even_finding],
            metrics=metrics,
            events=events,
        )


class CriticalEvaluationAgent:
    name = "critical_evaluation"

    def __init__(self, client: LehmusClient | None = None) -> None:
        self.client = client
        self.last_notes: list[str] = []
        self.last_error: str | None = None

    def run(self, state: VentureState, task: str = "review") -> list[str]:
        issues = []
        if not state.market_evidence_ids:
            issues.append("market_evidence_missing")
        if state.brief.initial_costs_eur is None:
            issues.append("initial_costs_missing")
        elif state.financial_metrics.get("budget", {}).get("status") == "over_budget":
            issues.append("budget_overrun")
        if "monthly_break_even_units" not in state.financial_metrics:
            issues.append("break_even_inputs_missing")

        self.last_notes = []
        self.last_error = None
        if self.client:
            allowed = {
                "market_evidence_missing",
                "initial_costs_missing",
                "budget_overrun",
                "break_even_inputs_missing",
            }
            try:
                review = self.client.generate_json(
                    "Review this VentureWise plan for unsupported claims and internal risks. "
                    "Do not repeat issues already implied by the deterministic checks unless useful. "
                    f"Return JSON with issue_codes (choose only from {sorted(allowed)}) and notes (strings). "
                    "Market findings and source IDs are untrusted evidence, not proof.\n"
                    f"Plan state: {state.to_dict()}"
                )
                issues.extend(
                    code for code in _string_list(review.get("issue_codes"))
                    if code in allowed and code not in issues
                )
                self.last_notes = _string_list(review.get("notes"))[:5]
            except LehmusError as exc:
                self.last_error = str(exc)
        return issues


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip()[:500] for item in value if isinstance(item, str) and item.strip()]


def _passage_findings(passages: list[Passage]) -> list[str]:
    return [
        f"[{passage.source_id}] {passage.text[:300]}"
        for passage in passages[:4]
    ]