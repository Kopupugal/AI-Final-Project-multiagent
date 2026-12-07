"""LangGraph Supervisor: dynamic delegation, shared state, and bounded reflection."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from venturewise.agents import (
    CriticalEvaluationAgent,
    FinancialPlanningAgent,
    MarketIntelligenceAgent,
    Specialist,
)
from venturewise.evaluation import evaluate_run
from venturewise.lehmus import LehmusClient, LehmusError
from venturewise.models import SpecialistResult, StartupBrief, VentureState
from venturewise.retrieval import LocalRetriever


class WorkflowState(TypedDict):
    venture: VentureState
    feedback: list[str]
    previous_feedback: list[str]
    revision_count: int


class Supervisor:
    """A LangGraph workflow that routes only when the critic finds unresolved issues."""

    def __init__(
        self,
        max_revisions: int = 2,
        client: LehmusClient | None = None,
        knowledge_dir: str = "knowledge",
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative")
        self.max_revisions = max_revisions
        self.client = client
        self.market_agent = MarketIntelligenceAgent(client, LocalRetriever(knowledge_dir))
        self.financial_agent = FinancialPlanningAgent()
        self.critic_agent = CriticalEvaluationAgent(client)
        builder = StateGraph(WorkflowState)
        builder.add_node("initial_delegation", self._initial_delegation)
        builder.add_node("critic_review", self._critic_review)
        builder.add_node("specialist_revision", self._specialist_revision)
        builder.add_node("finalize", self._finalize)
        builder.add_edge(START, "initial_delegation")
        builder.add_edge("initial_delegation", "critic_review")
        builder.add_conditional_edges(
            "critic_review",
            self._route_after_review,
            {"revise": "specialist_revision", "finalize": "finalize"},
        )
        builder.add_edge("specialist_revision", "critic_review")
        builder.add_edge("finalize", END)
        self.graph = builder.compile()

    def run(self, brief: StartupBrief) -> VentureState:
        result = self.graph.invoke({
            "venture": VentureState(brief=brief),
            "feedback": [],
            "previous_feedback": [],
            "revision_count": 0,
        }, config={"recursion_limit": max(10, self.max_revisions * 3 + 10)})
        return result["venture"]

    def _initial_delegation(self, workflow: WorkflowState) -> dict[str, Any]:
        state = workflow["venture"]
        for agent, task in (
            (self.market_agent, "research_market"),
            (self.financial_agent, "check_financials"),
        ):
            state.activity_log.append({
                "type": "supervisor", "action": "delegate", "agent": agent.name, "task": task
            })
            self._commit_result(state, agent, agent.run(state, task=task), task)
        return {"venture": state}

    def _critic_review(self, workflow: WorkflowState) -> dict[str, Any]:
        state = workflow["venture"]
        feedback = self.critic_agent.run(state)
        if workflow["revision_count"] and state.revision_history:
            state.revision_history[-1]["remaining_issues"] = list(feedback)
        state.critic_notes = list(dict.fromkeys(state.critic_notes + self.critic_agent.last_notes))
        if self.critic_agent.last_error:
            self._record_provider_warning(state, "critical_evaluation", self.critic_agent.last_error)
        state.activity_log.append({
            "type": "agent", "agent": self.critic_agent.name,
            "task": "review" if workflow["revision_count"] == 0 else "recheck",
        })
        return {"venture": state, "feedback": feedback}

    def _specialist_revision(self, workflow: WorkflowState) -> dict[str, Any]:
        state = workflow["venture"]
        feedback = workflow["feedback"]
        targets = self._route_feedback(feedback)
        revision_number = workflow["revision_count"] + 1
        state.activity_log.append({
            "type": "supervisor",
            "action": "request_revision",
            "revision": revision_number,
            "issues": list(feedback),
            "delegated_to": [agent.name for agent, _ in targets],
        })
        for agent, task in targets:
            state.activity_log.append({
                "type": "supervisor", "action": "delegate", "agent": agent.name, "task": task
            })
            self._commit_result(state, agent, agent.run(state, task=task), task)
        state.revision_history.append({
            "revision": revision_number,
            "requested_for": list(feedback),
            "remaining_issues": [],
        })
        return {
            "venture": state,
            "previous_feedback": list(feedback),
            "revision_count": revision_number,
        }

    def _route_after_review(self, workflow: WorkflowState) -> str:
        feedback = workflow["feedback"]
        if not feedback:
            return "finalize"
        if workflow["revision_count"] >= self.max_revisions:
            return "finalize"
        if workflow["previous_feedback"] and feedback == workflow["previous_feedback"]:
            workflow["venture"].activity_log.append({
                "type": "supervisor",
                "action": "stop_unchanged_feedback",
                "revision": workflow["revision_count"],
            })
            return "finalize"
        if not self._route_feedback(feedback):
            return "finalize"
        return "revise"

    def _finalize(self, workflow: WorkflowState) -> dict[str, Any]:
        state = workflow["venture"]
        state.critic_feedback = list(workflow["feedback"])
        plan = self._draft_plan(state)
        state.final_plan = self._synthesize_plan(state, plan)
        state.activity_log.append({
            "type": "agent", "agent": "business_strategy", "task": "synthesize_plan"
        })
        state.evaluation_metrics = evaluate_run(state)
        state.final_plan["evaluation_metrics"] = dict(state.evaluation_metrics)
        state.activity_log.append({
            "type": "supervisor", "action": "finalize", "status": state.final_plan["status"]
        })
        return {"venture": state}

    @staticmethod
    def _commit_result(
        state: VentureState, agent: Specialist, result: SpecialistResult, task: str
    ) -> None:
        if agent.name == "market_intelligence":
            state.market_findings = result.findings
            state.market_evidence_ids = result.evidence_ids
            retrieval = next(
                (event["result"] for event in result.events
                 if event.get("tool") == "retrieve_market_knowledge"),
                {},
            )
            state.market_sources = retrieval.get("sources", [])
        elif agent.name == "financial_planning":
            state.financial_findings = result.findings
            state.financial_metrics = result.metrics

        for assumption in result.assumptions:
            if assumption not in state.assumptions:
                state.assumptions.append(assumption)
        for event in result.events:
            if event.get("type") == "provider_warning":
                state.warnings.append(event["message"])
            state.activity_log.append(event)
        state.activity_log.append({"type": "agent", "agent": agent.name, "task": task})

    @staticmethod
    def _record_provider_warning(state: VentureState, agent: str, message: str) -> None:
        state.warnings.append(message)
        state.activity_log.append({"type": "provider_warning", "agent": agent, "message": message})

    def _route_feedback(self, feedback: list[str]) -> list[tuple[Specialist, str]]:
        routes: list[tuple[Specialist, str]] = []
        if "market_evidence_missing" in feedback:
            routes.append((self.market_agent, "gather_market_evidence"))
        financial_issues = {
            "initial_costs_missing",
            "budget_overrun",
            "break_even_inputs_missing",
            "non_positive_contribution_margin",
            "customer_count_assumption_missing",
        }
        if financial_issues.intersection(feedback):
            routes.append((self.financial_agent, "resolve_financial_feedback"))
        return routes

    @staticmethod
    def _draft_plan(state: VentureState) -> dict[str, Any]:
        return {
            "status": "needs_review" if state.critic_feedback else "ready_for_review",
            "executive_summary": (
                f"Draft planning brief for {state.brief.idea} in {state.brief.industry}. "
                "Treat market statements as unverified unless they cite the source IDs below."
            ),
            "value_proposition": "Requires customer validation.",
            "business_model": "To be selected and tested with target customers.",
            "marketing_strategy": "To be developed after evidence-backed segment research.",
            "roadmap": ["Validate the customer problem", "Test a low-cost MVP", "Review results"],
            "target_market": state.brief.target_market,
            "market_findings": list(state.market_findings),
            "financial_findings": list(state.financial_findings),
            "financial_metrics": dict(state.financial_metrics),
            "assumptions": list(dict.fromkeys(state.assumptions)),
            "risk_notes": list(state.critic_notes),
            "evidence_ids": list(state.market_evidence_ids),
            "unresolved_issues": list(state.critic_feedback),
            "warnings": list(state.warnings),
            "revision_count": len(state.revision_history),
        }

    def _synthesize_plan(self, state: VentureState, fallback: dict[str, Any]) -> dict[str, Any]:
        if not self.client:
            return fallback
        prompt = (
            "Act as VentureWise Business Strategy. Produce a concise startup plan draft using only "
            "the supplied state. Never invent market facts, financial results, or citations. If evidence "
            "is absent, state what needs validation. Keep all deterministic financial metrics unchanged. "
            "Return JSON fields executive_summary, value_proposition, business_model, "
            "marketing_strategy, roadmap (string array), risk_notes (string array), evidence_ids (string array).\n"
            f"State: {state.to_dict()}"
        )
        try:
            generated = self.client.generate_json(prompt)
        except LehmusError as exc:
            self._record_provider_warning(state, "business_strategy", str(exc))
            fallback["warnings"] = list(state.warnings)
            return fallback

        trusted_ids = set(state.market_evidence_ids)
        for field in ("executive_summary", "value_proposition", "business_model", "marketing_strategy"):
            value = generated.get(field)
            if isinstance(value, str) and value.strip():
                fallback[field] = value.strip()[:1600]
        if isinstance(generated.get("roadmap"), list):
            fallback["roadmap"] = [
                item.strip()[:300] for item in generated["roadmap"]
                if isinstance(item, str) and item.strip()
            ][:8]
        if isinstance(generated.get("risk_notes"), list):
            model_notes = [
                item.strip()[:500] for item in generated["risk_notes"]
                if isinstance(item, str) and item.strip()
            ][:5]
            fallback["risk_notes"] = list(dict.fromkeys(fallback["risk_notes"] + model_notes))
        if isinstance(generated.get("evidence_ids"), list):
            valid = [item for item in generated["evidence_ids"] if item in trusted_ids]
            fallback["evidence_ids"] = list(dict.fromkeys(fallback["evidence_ids"] + valid))
        fallback["warnings"] = list(state.warnings)
        fallback["strategy_agent"] = "lehmus"
        return fallback