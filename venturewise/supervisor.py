"""LangGraph Supervisor: dynamic delegation, shared state, and bounded reflection."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from dataclasses import replace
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
        retrieval_mode: str = "lexical",
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative")
        self.max_revisions = max_revisions
        self.client = client
        if retrieval_mode == "semantic":
            from venturewise.semantic_retrieval import SemanticRetriever

            retriever = SemanticRetriever(knowledge_dir)

        elif retrieval_mode == "lexical":
            retriever = LocalRetriever(knowledge_dir)

        else:
            raise ValueError("Unknown retrieval mode.")

        self.market_agent = MarketIntelligenceAgent(
            client, retriever
        )
        self.financial_agent = FinancialPlanningAgent(client)        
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

    def _plan_delegation(self, state: VentureState):
        agents = {
            "market_intelligence": self.market_agent,
            "financial_planning": self.financial_agent,
        }

        default_tasks = [
            (self.market_agent, "research_market"),
            (self.financial_agent, "check_financials"),
        ]

        if not self.client:
            return default_tasks

        prompt = (
            "You are the VentureWise Supervisor.\n"
            "Analyse the startup brief and decide which specialist "
            "should work first and what each specialist should do.\n"
            "Available agents:\n"
            "- market_intelligence: market and customer research\n"
            "- financial_planning: financial feasibility and risks\n"
            "Both agents must be assigned one task each.\n"
            "Prioritize the most important startup constraint.\n"
            "Return JSON in this format:\n"
            '{"tasks": [{"agent": "agent_name", "task": "instruction"}]}\n'
            f"Startup brief: {state.brief}"
        )

        try:
            decision = self.client.generate_json(prompt)
            tasks = decision.get("tasks", [])

            if not isinstance(tasks, list):
                raise ValueError("Invalid delegation tasks")

            selected = []
            assigned = set()

            for item in tasks:
                if not isinstance(item, dict):
                    continue

                name = item.get("agent")
                task = item.get("task")

                if not isinstance(name, str):
                    continue

                if name not in agents or name in assigned:
                    continue

                if not isinstance(task, str) or not task.strip():
                    continue

                selected.append((agents[name], task.strip()[:500]))
                assigned.add(name)

            if assigned != set(agents):
                raise ValueError("Required specialist missing")

            state.activity_log.append({
                "type": "supervisor",
                "action": "plan_delegation",
                "selected_by": "llm",
                "tasks": [
                    {"agent": agent.name, "task": task}
                    for agent, task in selected
                ],
            })

            return selected

        except (LehmusError, ValueError) as exc:
            self._record_provider_warning(
                state, "supervisor", str(exc)
            )

            state.activity_log.append({
                "type": "supervisor",
                "action": "delegation_fallback",
                "selected_by": "default",
            })

            return default_tasks

    
    def _initial_delegation(
        self, workflow: WorkflowState
    ) -> dict[str, Any]:

        state = workflow["venture"]
        tasks = self._plan_delegation(state)

        for agent, task in tasks:
            state.activity_log.append({
                "type": "supervisor",
                "action": "delegate",
                "agent": agent.name,
                "task": task,
            })

            result = agent.run(state, task=task)
            self._commit_result(state, agent, result, task)

        return {"venture": state}

  
    def _critic_review(
        self, workflow: WorkflowState
    ) -> dict[str, Any]:

        state = workflow["venture"]

        if state.candidate_brief is not None:
            feedback = self._review_candidate(state)

            notes = state.candidate_strategy.get(
                "critic_notes", []
            )

            if state.business_model_candidates:
                state.business_model_candidates[-1] = dict(
                    state.candidate_strategy
                )

        else:
            feedback = self.critic_agent.run(state)
            notes = self.critic_agent.last_notes

            if self.critic_agent.last_error:
                self._record_provider_warning(
                    state,
                    "critical_evaluation",
                    self.critic_agent.last_error,
                )

            state.activity_log.append({
                "type": "agent",
                "agent": self.critic_agent.name,
                "task": (
                    "review"
                    if workflow["revision_count"] == 0
                    else "recheck"
                ),
            })

        state.critic_notes = list(dict.fromkeys(
            state.critic_notes + notes
        ))

        if workflow["revision_count"] and state.revision_history:
            state.revision_history[-1]["remaining_issues"] = list(
                feedback
            )

            state.revision_history[-1]["candidate_strategy"] = dict(
                state.candidate_strategy
            )

        return {
            "venture": state,
            "feedback": feedback,
        }

    def _propose_strategy(self, state: VentureState, feedback: list[str]):
        if not self.client:
            return

        prompt = (
            "You are the VentureWise Business Strategy Agent.\n"
            "Propose a revised business strategy that addresses "
            "the critic's feedback.\n"
            f"Original startup brief: {state.brief}\n"
            f"Current startup brief: {state.active_brief()}\n"
            f"Critic feedback: {feedback}\n"
            f"Market findings: {state.market_findings}\n"
            f"Original financial metrics: {state.financial_metrics}\n"
            f"Candidate financial metrics: {state.candidate_financial_metrics}\n"
            f"Current candidate strategy: {state.candidate_strategy}\n"           
            "Do not change the available budget or target market. "
            "Explain how proposed cost reductions can be achieved. "
            "All revised financial values are hypothetical assumptions. "
            "Do not invent customer demand or market evidence. "
            "Use null when a revised cost cannot be estimated.\n"
            "Return JSON with these fields:\n"
            "business_model, strategy, initial_costs_eur, rationale."
        )

        try:
            proposal = self.client.generate_json(prompt)

            for name in ("business_model", "strategy", "rationale"):
                value = proposal.get(name)

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing proposal field: {name}")

            revised_cost = proposal.get("initial_costs_eur")

            if revised_cost is None:
                raise ValueError("No revised cost estimate supplied")

            if isinstance(revised_cost, bool) or not isinstance(
                revised_cost, (int, float)
            ):
                raise ValueError("Invalid revised cost estimate")

            candidate = replace(
                state.active_brief(),
                initial_costs_eur=revised_cost,
            )

            strategy = {
                "business_model": proposal["business_model"],
                "strategy": proposal["strategy"],
                "rationale": proposal["rationale"],
                "initial_costs_eur": revised_cost,
                "status": "hypothetical",
            }

            state.candidate_brief = candidate
            state.candidate_strategy = strategy
            state.candidate_financial_metrics = {}
            state.business_model_candidates.append(dict(strategy))

            state.activity_log.append({
                "type": "supervisor",
                "action": "propose_strategy",
                "selected_by": "llm",
                "proposal": strategy,
            })

        except (LehmusError, ValueError, TypeError) as exc:
            self._record_provider_warning(
                state, "business_strategy", str(exc)
            )


    def _evaluate_candidate(self, state: VentureState):
        if state.candidate_brief is None:
            return

        candidate_state = VentureState(
            brief=state.candidate_brief
        )

        candidate_state.market_findings = list(
            state.market_findings
        )

        candidate_state.market_evidence_ids = list(
            state.market_evidence_ids
        )

        result = self.financial_agent.run(
            candidate_state,
            task=(
                "Evaluate the hypothetical revised strategy. "
                "Check budget compliance, break-even and cash runway. "
                "Do not treat revised costs as verified facts. "
                f"Proposed strategy: {state.candidate_strategy}"
            ),
        )

        state.candidate_financial_metrics = result.metrics

        state.candidate_strategy["financial_metrics"] = result.metrics
        state.candidate_strategy["financial_findings"] = result.findings
        state.candidate_strategy["assumptions"] = result.assumptions

        for event in result.events:
            state.activity_log.append({
                **event,
                "phase": "candidate_evaluation",
            })

        state.activity_log.append({
            "type": "supervisor",
            "action": "evaluate_candidate",
            "agent": self.financial_agent.name,
            "metrics": result.metrics,
        })


    def _review_candidate(self, state: VentureState):
        if state.candidate_brief is None:
            return []

        if not state.candidate_financial_metrics:
            return ["candidate_not_evaluated"]

        candidate_state = VentureState(
            brief=state.candidate_brief
        )

        candidate_state.market_findings = list(
            state.market_findings
        )

        candidate_state.market_evidence_ids = list(
            state.market_evidence_ids
        )

        candidate_state.market_sources = list(
            state.market_sources
        )

        candidate_state.financial_metrics = (
            state.candidate_financial_metrics
        )

        candidate_state.financial_findings = (
            state.candidate_strategy.get(
                "financial_findings", []
            )
        )

        candidate_state.assumptions = (
            state.candidate_strategy.get("assumptions", [])
        )

        feedback = list(
            self.critic_agent.run(candidate_state)
        )

        metrics = state.candidate_financial_metrics

        scenario = metrics.get("scenario_analysis", {})
        base = scenario.get("scenarios", {}).get(
            "base_assumption", {}
        )

        if base.get("monthly_net_burn_eur", 0) > 0:
            feedback.append("negative_operating_cash_flow")

            if base.get("cash_runway_months") == 0:
                feedback.append("insufficient_cash_runway")

        feedback = list(dict.fromkeys(feedback))

        state.candidate_strategy["critic_feedback"] = feedback
        state.candidate_strategy["critic_notes"] = list(
            self.critic_agent.last_notes
        )

        state.candidate_strategy["review_status"] = (
            "needs_revision" if feedback
            else "passes_current_checks"
        )

        if self.critic_agent.last_error:
            self._record_provider_warning(
                state,
                "critical_evaluation",
                self.critic_agent.last_error,
            )

        state.activity_log.append({
            "type": "agent",
            "agent": self.critic_agent.name,
            "task": "review_candidate",
            "feedback": feedback,
        })

        return feedback




    def _specialist_revision(
        self, workflow: WorkflowState
    ) -> dict[str, Any]:

        state = workflow["venture"]
        feedback = workflow["feedback"]
        targets = self._plan_revision(state, feedback)
        revision_number = workflow["revision_count"] + 1

        state.activity_log.append({
            "type": "supervisor",
            "action": "request_revision",
            "revision": revision_number,
            "issues": list(feedback),
            "delegated_to": [
                agent.name for agent, _ in targets
            ],
        })

        for agent, task in targets:
            state.activity_log.append({
                "type": "supervisor",
                "action": "delegate",
                "agent": agent.name,
                "task": task,
            })

            if self.client and agent.name == "financial_planning":
                self._propose_strategy(state, feedback)

                if state.candidate_brief is not None:
                    self._evaluate_candidate(state)
                    continue

            result = agent.run(state, task=task)
            self._commit_result(state, agent, result, task)

        state.revision_history.append({
            "revision": revision_number,
            "requested_for": list(feedback),
            "remaining_issues": [],
            "candidate_strategy": dict(
                state.candidate_strategy
            ),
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


    def _finalize(
        self, workflow: WorkflowState
    ) -> dict[str, Any]:

        state = workflow["venture"]
        state.critic_feedback = list(workflow["feedback"])

        plan = self._draft_plan(state)

        if state.candidate_brief is not None:
            plan["original_financial_metrics"] = dict(
                state.financial_metrics
            )

            plan["candidate_strategy"] = dict(
                state.candidate_strategy
            )

            plan["candidate_financial_metrics"] = dict(
                state.candidate_financial_metrics
            )

            plan["business_model_candidates"] = list(
                state.business_model_candidates
            )

            plan["candidate_status"] = (
                "hypothetical_requires_validation"
            )

        state.final_plan = self._synthesize_plan(state, plan)

        state.activity_log.append({
            "type": "agent",
            "agent": "business_strategy",
            "task": "synthesize_plan",
        })

        state.evaluation_metrics = evaluate_run(state)

        state.final_plan["evaluation_metrics"] = dict(
            state.evaluation_metrics
        )

        state.activity_log.append({
            "type": "supervisor",
            "action": "finalize",
            "status": state.final_plan["status"],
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
            "negative_operating_cash_flow",
            "insufficient_cash_runway",
            "candidate_not_evaluated",
        }
        if financial_issues.intersection(feedback):
            routes.append((self.financial_agent, "resolve_financial_feedback"))
        return routes

    def _plan_revision(self, state: VentureState, feedback: list[str]):
        default_tasks = self._route_feedback(feedback)

        if not self.client or not default_tasks:
            return default_tasks

        agents = {
            agent.name: agent
            for agent, task in default_tasks
        }

        prompt = (
            "You are the VentureWise Supervisor.\n"
            "The critic has identified problems in the startup plan.\n"
            "Assign a specific revision task to each required agent.\n"
            f"Required agents: {list(agents)}\n"
            f"Startup brief: {state.brief}\n"
            f"Critic feedback: {feedback}\n"
            f"Critic notes: {state.critic_notes}\n"
            f"Original financial metrics: {state.financial_metrics}\n"
            f"Candidate financial metrics: {state.candidate_financial_metrics}\n"
            f"Current candidate strategy: {state.candidate_strategy}\n"
            f"Market findings: {state.market_findings}\n"
            "Do not invent financial inputs or market evidence. "
            "Clearly identify any information that is missing. "
            "Assign every required agent exactly one task.\n"
            "Return JSON in this format:\n"
            '{"tasks": [{"agent": "agent_name", "task": "instruction"}]}'
        )

        try:
            decision = self.client.generate_json(prompt)
            tasks = decision.get("tasks", [])

            if not isinstance(tasks, list):
                raise ValueError("Invalid revision tasks")

            selected = []
            assigned = set()

            for item in tasks:
                if not isinstance(item, dict):
                    continue

                name = item.get("agent")
                task = item.get("task")

                if not isinstance(name, str):
                    continue

                if name not in agents or name in assigned:
                    continue

                if not isinstance(task, str) or not task.strip():
                    continue

                selected.append((agents[name], task.strip()[:500]))
                assigned.add(name)

            if assigned != set(agents):
                raise ValueError("Required revision agent missing")

            state.activity_log.append({
                "type": "supervisor",
                "action": "plan_revision",
                "selected_by": "llm",
                "tasks": [
                    {"agent": agent.name, "task": task}
                    for agent, task in selected
                ],
            })

            return selected

        except (LehmusError, ValueError) as exc:
            self._record_provider_warning(
                state, "supervisor", str(exc)
            )

            state.activity_log.append({
                "type": "supervisor",
                "action": "revision_fallback",
                "selected_by": "default",
            })

            return default_tasks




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
            "Distinguish original financial results from hypothetical candidate results. "
            "Never describe a candidate as financially validated when unresolved issues remain. "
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