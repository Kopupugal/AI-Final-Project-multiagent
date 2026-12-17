"""Run VentureWise from the command line."""

import argparse
import json

from venturewise.models import StartupBrief
from venturewise.lehmus import LehmusClient
from venturewise.supervisor import Supervisor


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an evidence-aware VentureWise plan draft.")
    parser.add_argument("--idea", required=True)
    parser.add_argument("--industry", required=True)
    parser.add_argument("--target-market", required=True)
    parser.add_argument("--budget-eur", required=True, type=float)
    parser.add_argument("--initial-costs-eur", type=float)
    parser.add_argument("--monthly-price-eur", type=float)
    parser.add_argument("--variable-cost-eur", type=float)
    parser.add_argument("--monthly-fixed-cost-eur", type=float)
    parser.add_argument("--expected-monthly-customers", type=int)
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument("--provider", choices=("mock", "lehmus"), default="mock")
    parser.add_argument("--knowledge-dir", default="knowledge")
    parser.add_argument(
        "--retrieval-mode",
        choices=("lexical", "semantic"),
        default="lexical",
    )
    args = parser.parse_args()

    brief = StartupBrief(
        idea=args.idea,
        industry=args.industry,
        target_market=args.target_market,
        budget_eur=args.budget_eur,
        initial_costs_eur=args.initial_costs_eur,
        monthly_price_eur=args.monthly_price_eur,
        variable_cost_eur=args.variable_cost_eur,
        monthly_fixed_cost_eur=args.monthly_fixed_cost_eur,
        expected_monthly_customers=args.expected_monthly_customers,
    )
    client = LehmusClient() if args.provider == "lehmus" else None
    state = Supervisor(
        max_revisions=args.max_revisions,
        client=client,
        knowledge_dir=args.knowledge_dir,
        retrieval_mode=args.retrieval_mode,
    ).run(brief)
    print(json.dumps(state.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()