"""Small, dependency-free data contracts shared by VentureWise agents."""

from dataclasses import asdict, dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class StartupBrief:
    idea: str
    industry: str
    target_market: str
    budget_eur: float
    initial_costs_eur: float | None = None
    monthly_price_eur: float | None = None
    variable_cost_eur: float | None = None
    monthly_fixed_cost_eur: float | None = None
    expected_monthly_customers: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("idea", "industry", "target_market"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")

        for field_name in (
            "budget_eur",
            "initial_costs_eur",
            "monthly_price_eur",
            "variable_cost_eur",
            "monthly_fixed_cost_eur",
        ):
            value = getattr(self, field_name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{field_name} must be a finite, non-negative number")
        if self.expected_monthly_customers is not None and (
            not isinstance(self.expected_monthly_customers, int)
            or isinstance(self.expected_monthly_customers, bool)
            or self.expected_monthly_customers < 0
        ):
            raise ValueError("expected_monthly_customers must be a non-negative integer")


@dataclass
class SpecialistResult:
    findings: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VentureState:
    brief: StartupBrief
    candidate_brief: StartupBrief | None = None
    candidate_strategy: dict[str, Any] = field(default_factory=dict)
    candidate_financial_metrics: dict[str, Any] = field(default_factory=dict)
    business_model_candidates: list[dict[str, Any]] = field(default_factory=list)
    market_findings: list[str] = field(default_factory=list)
    market_evidence_ids: list[str] = field(default_factory=list)
    market_sources: list[dict[str, Any]] = field(default_factory=list)
    financial_findings: list[str] = field(default_factory=list)
    financial_metrics: dict[str, Any] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    critic_feedback: list[str] = field(default_factory=list)
    critic_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    revision_history: list[dict[str, Any]] = field(default_factory=list)
    activity_log: list[dict[str, Any]] = field(default_factory=list)
    final_plan: dict[str, Any] = field(default_factory=dict)
    evaluation_metrics: dict[str, Any] = field(default_factory=dict)

    def active_brief(self) -> StartupBrief:
        if self.candidate_brief is not None:
            return self.candidate_brief

        return self.brief

    
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of shared state."""
        return asdict(self)