"""Mock specialist agents used to build the Supervisor before team integration."""

import re
from typing import Protocol

from venturewise.lehmus import LehmusClient, LehmusError
from venturewise.models import SpecialistResult, VentureState
from venturewise.retrieval import LocalRetriever, Passage
from venturewise.tools import (
    calculate_break_even_units,
    get_financial_tools,
    run_financial_scenario,
    validate_budget,
    validate_evidence_ids,
)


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
        brief = state.active_brief()

        query = (
            f"{brief.idea} {brief.industry} "
            f"{brief.target_market} "
            f"customer market competitors {task}"
        )
        passages = self.retriever.search(query)
        valid_ids = {passage.source_id for passage in passages}
        events = [{
            "type": "tool",
            "tool": "retrieve_market_knowledge",
            "agent": self.name,
            "result": {
                "retrieval_method": type(self.retriever).__name__,
                "query": query,
                "matched_passages": len(passages),
                "source_ids": sorted(valid_ids),
                "sources": [
                    {
                        "source_id": p.source_id,
                        "title": p.title,
                        "source": p.source,
                        "url": p.url,
                        "published_date": p.published_date,
                        "text": p.text,
                        "score": p.score,
                    }
                    for p in passages
                ],
            },
        }]

        if self.client:
            evidence_text = "\n".join(
                f"[{p.source_id}] {p.title} ({p.source}; URL={p.url or 'not supplied'}; "
                f"date={p.published_date or 'not supplied'}): {p.text}"
                for p in passages
            ) or "No source passages matched. Do not invent market facts."
            prompt = (
                "You are VentureWise Market Intelligence. Use only the passages below for factual claims. "
                "Separate sourced findings from assumptions and suggested research questions. "
                "Cite only the provided source IDs. Return JSON with string arrays findings, assumptions, "
                "and evidence_ids.\n"
                f"Startup brief: idea={brief.idea}; industry={brief.industry}; "
                f"Assigned task: {task}\n"
                f"target market={brief.target_market}.\nPassages:\n{evidence_text}"
            )
            try:
                answer = self.client.generate_json(prompt)
                findings = _string_list(answer.get("findings"))
                assumptions = _string_list(answer.get("assumptions"))
                cited_in_findings = re.findall(r"\b(src-[a-zA-Z0-9_-]+)\b", " ".join(findings))
                evidence_check = validate_evidence_ids(
                    _string_list(answer.get("evidence_ids")) + cited_in_findings,
                    valid_ids,
                )
                evidence_ids = evidence_check["valid_ids"]
                findings = _sanitize_citations(findings, valid_ids)
                events.append({
                    "type": "tool",
                    "tool": "validate_evidence_ids",
                    "agent": self.name,
                    "result": evidence_check,
                })
                if evidence_check["invalid_ids"]:
                    assumptions.append(
                        "Unrecognized source references returned by the model were discarded."
                    )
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
    def __init__(self, client: LehmusClient | None = None):
        self.client = client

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
        assumptions = []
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

        has_unit_economics = all(value is not None for value in (
            brief.monthly_price_eur,
            brief.variable_cost_eur,
            brief.monthly_fixed_cost_eur,
        ))
        if (
            has_unit_economics
            and brief.expected_monthly_customers is not None
            and brief.initial_costs_eur is not None
        ):
            scenario = run_financial_scenario(
                budget_eur=brief.budget_eur,
                initial_costs_eur=brief.initial_costs_eur,
                monthly_price_eur=brief.monthly_price_eur,
                variable_cost_eur=brief.variable_cost_eur,
                monthly_fixed_cost_eur=brief.monthly_fixed_cost_eur,
                expected_monthly_customers=brief.expected_monthly_customers,
            )
            metrics["scenario_analysis"] = scenario
            events.append({
                "type": "tool",
                "tool": "run_financial_scenario",
                "agent": self.name,
                "result": scenario,
            })
        elif has_unit_economics and brief.expected_monthly_customers is not None:
            assumptions.append(
                "Initial costs are missing; cash runway cannot be calculated reliably."
            )
        elif has_unit_economics:
            assumptions.append(
                "Customer volume was not supplied; no revenue or cash-runway scenario is forecast."
            )

        if "monthly_break_even_units" not in metrics:
            break_even_finding = "Break-even not calculated; monthly price and cost assumptions are incomplete."
        elif metrics["monthly_break_even_units"] is None:
            break_even_finding = "No finite break-even: price does not exceed variable cost."
        else:
            break_even_finding = "Monthly break-even units were calculated from the supplied assumptions."
        findings = [f"Budget check: {budget_result['status']}.", break_even_finding]
        if "scenario_analysis" in metrics:
            findings.append(
                "Low/base/upside values are customer-count sensitivity cases, not demand forecasts."
            )
        elif has_unit_economics and brief.expected_monthly_customers is None:
            findings.append("Cash runway omitted until the user supplies a monthly customer assumption.")
        elif has_unit_economics:
            findings.append("Cash runway omitted until initial costs are supplied.")

        
        if self.client:
            analysis = self.analyse_finances(state, task, metrics)

            findings.append(analysis["text"])

            for call in analysis["tool_calls"]:
                events.append({
                    **call,
                    "type": "tool",
                    "agent": self.name,
                    "selected_by": "llm",
                })

            events.append({
                "type": "llm_usage",
                "agent": self.name,
                "usage": analysis["usage"],
                "latency_seconds": analysis["latency_seconds"],
                "rounds": analysis["rounds"],
            })

        return SpecialistResult(
            findings=findings,
            metrics=metrics,
            events=events,
            assumptions=assumptions,
        )


    def analyse_finances(self, state: VentureState, task: str, metrics: dict):
        tools, handlers = get_financial_tools()
        brief = state.brief

        prompt = (
            "You are the Financial Planning Agent of VentureWise.\n"
            f"Assigned task: {task}\n"
            "Monthly net burn must be non-negative. "
            "Calculate net burn as max(0, monthly expenses minus monthly revenue). "
            "If revenue covers expenses, monthly net burn is zero. "
            "Use only supplied financial inputs when calling tools. "
            "Do not replace missing financial inputs with invented values. "
            "Clearly distinguish hypothetical alternatives from original assumptions. "
            f"Startup brief: {brief}\n"
            f"Verified financial metrics: {metrics}\n"
            "Choose relevant financial tools to analyse the startup. "
            "Use the supplied financial values and do not invent missing inputs. "
            "Explain financial feasibility, risks and possible improvements. "
            "Clearly label hypothetical alternatives as assumptions. "
            "Do not present customer sensitivity cases as demand forecasts."
            
        )

        return self.client.run_with_tools(
            prompt=prompt,
            tools=tools,
            handlers=handlers,
            max_rounds=3,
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
        elif state.financial_metrics["monthly_break_even_units"] is None:
            issues.append("non_positive_contribution_margin")
        if state.brief.expected_monthly_customers is None:
            issues.append("customer_count_assumption_missing")

        note_by_issue = {
            "market_evidence_missing": "No retrievable source IDs support the market findings.",
            "initial_costs_missing": "Initial costs are missing, so budget headroom cannot be verified.",
            "budget_overrun": "Supplied initial costs exceed the available budget.",
            "break_even_inputs_missing": "Monthly price or cost inputs are missing for break-even.",
            "non_positive_contribution_margin": "Price does not exceed variable cost; finite break-even is unavailable.",
            "customer_count_assumption_missing": "Revenue and cash runway require a user-supplied monthly customer assumption.",
        }
        self.last_notes = [note_by_issue[issue] for issue in issues]
        self.last_error = None
        if self.client:
            allowed = {
                "market_evidence_missing",
                "initial_costs_missing",
                "budget_overrun",
                "break_even_inputs_missing",
                "non_positive_contribution_margin",
                "customer_count_assumption_missing",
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
                self.last_notes = list(dict.fromkeys(
                    self.last_notes + _string_list(review.get("notes"))
                ))[:8]
            except LehmusError as exc:
                self.last_error = str(exc)
        return issues


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip()[:500] for item in value if isinstance(item, str) and item.strip()]


def _sanitize_citations(findings: list[str], valid_ids: set[str]) -> list[str]:
    def replace(match: re.Match[str]) -> str:
        source_id = match.group(1)
        return match.group(0) if source_id in valid_ids else "[unverified citation removed]"

    return [re.sub(r"\[?(src-[a-zA-Z0-9_-]+)\]?", replace, finding) for finding in findings]


def _passage_findings(passages: list[Passage]) -> list[str]:
    return [
        f"[{passage.source_id}] {passage.text[:300]}"
        for passage in passages[:4]
    ]