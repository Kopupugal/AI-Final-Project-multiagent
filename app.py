"""Streamlit dashboard for the VentureWise planning workflow."""

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from venturewise.lehmus import LehmusClient, LehmusError
from venturewise.models import StartupBrief
from venturewise.supervisor import Supervisor


st.set_page_config(
    page_title="VentureWise",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 VentureWise")
st.caption(
    "Autonomous multi-agent startup planning "
    "| LangGraph | Knowledge augmentation | Reflection"
)


def show_items(items):
    for item in items or []:
        st.markdown(f"- {item}")


def show_financial_metrics(metrics):
    if not metrics:
        st.info("No financial metrics available.")
        return

    break_even = metrics.get("monthly_break_even_units")

    scenarios = metrics.get(
        "scenario_analysis", {}
    ).get("scenarios", {})

    base = scenarios.get("base_assumption", {})

    burn = base.get("monthly_net_burn_eur")
    runway = base.get("cash_runway_months")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Break-even customers",
        break_even if break_even is not None else "N/A",
    )

    col2.metric(
        "Monthly net burn",
        f"€{burn:,.2f}" if burn is not None else "N/A",
    )

    col3.metric(
        "Cash runway",
        f"{runway} months" if runway is not None else "N/A",
    )

    if scenarios:
        st.markdown("#### Financial sensitivity scenarios")

        rows = []

        for name, values in scenarios.items():
            rows.append({
                "Scenario": name.replace("_", " ").title(),
                **values,
            })

        frame = pd.DataFrame(rows)

        st.dataframe(
            frame,
            hide_index=True,
            use_container_width=True,
        )

        if "monthly_net_burn_eur" in frame.columns:
            st.bar_chart(
                frame.set_index("Scenario")[
                    "monthly_net_burn_eur"
                ]
            )

    with st.expander("Detailed financial calculations"):
        st.json(metrics)


with st.sidebar:
    st.header("Startup brief")

    idea = st.text_area(
        "Startup idea",
        "Affordable student learning subscription app",
    )

    industry = st.text_input(
        "Industry",
        "Education technology",
    )

    target_market = st.text_input(
        "Target market",
        "University students in Finland",
    )

    budget = st.number_input(
        "Available budget (€)",
        min_value=0.0,
        value=10000.0,
        step=500.0,
    )

    initial_costs = st.number_input(
        "Estimated initial costs (€)",
        min_value=0.0,
        value=15000.0,
        step=500.0,
    )

    monthly_price = st.number_input(
        "Monthly price per customer (€)",
        min_value=0.0,
        value=10.0,
    )

    variable_cost = st.number_input(
        "Monthly variable cost per customer (€)",
        min_value=0.0,
        value=2.0,
    )

    fixed_costs = st.number_input(
        "Monthly fixed costs (€)",
        min_value=0.0,
        value=1000.0,
        step=100.0,
    )

    expected_customers = st.number_input(
        "Expected monthly customers (your assumption)",
        min_value=0,
        value=100,
        step=10,
    )

    st.divider()
    st.header("Agent configuration")

    provider = st.radio(
        "Model provider",
        ("Offline mock", "Lehmus live"),
    )

    retrieval_mode = st.selectbox(
        "Knowledge retrieval",
        ("semantic", "lexical"),
    )

    max_revisions = st.slider(
        "Maximum reflection cycles",
        min_value=0,
        max_value=3,
        value=2,
    )

    use_builtin_knowledge = st.checkbox(
        "Use built-in knowledge corpus",
        value=True,
    )

    uploads = st.file_uploader(
        "Additional evidence (.txt / .md)",
        type=("txt", "md"),
        accept_multiple_files=True,
    )

    generate = st.button(
        "Generate business plan",
        type="primary",
        use_container_width=True,
    )


st.info(
    "VentureWise generates evidence-aware business drafts. "
    "Financial projections and revised costs are hypothetical "
    "and require human validation."
)

if provider == "Offline mock":
    st.caption(
        "Offline mode demonstrates the workflow without "
        "live LLM reasoning."
    )


if generate:
    st.session_state.pop("venturewise_result", None)

    try:
        brief = StartupBrief(
            idea=idea,
            industry=industry,
            target_market=target_market,
            budget_eur=budget,
            initial_costs_eur=initial_costs,
            monthly_price_eur=monthly_price,
            variable_cost_eur=variable_cost,
            monthly_fixed_cost_eur=fixed_costs,
            expected_monthly_customers=expected_customers,
        )

        client = (
            LehmusClient(timeout=180)
            if provider == "Lehmus live"
            else None
        )

        with tempfile.TemporaryDirectory(
            prefix="venturewise-"
        ) as temp_dir:

            knowledge_dir = Path(temp_dir) / "knowledge"
            knowledge_dir.mkdir()

            builtin_dir = (
                Path(__file__).resolve().parent / "knowledge"
            )

            if use_builtin_knowledge and builtin_dir.exists():
                shutil.copytree(
                    builtin_dir,
                    knowledge_dir,
                    dirs_exist_ok=True,
                )

            upload_dir = knowledge_dir / "uploads"
            upload_dir.mkdir(exist_ok=True)

            for upload in uploads or []:
                safe_name = Path(upload.name).name

                (upload_dir / safe_name).write_bytes(
                    upload.getvalue()
                )

            with st.spinner(
                "Agents are researching, calculating, "
                "reviewing and refining your strategy..."
            ):
                state = Supervisor(
                    client=client,
                    knowledge_dir=str(knowledge_dir),
                    retrieval_mode=retrieval_mode,
                    max_revisions=max_revisions,
                ).run(brief)

        st.session_state["venturewise_result"] = state.to_dict()

        st.session_state["run_settings"] = {
            "provider": provider,
            "retrieval_mode": retrieval_mode,
            "max_revisions": max_revisions,
        }

    except (ValueError, LehmusError) as exc:
        st.error(str(exc))


result = st.session_state.get("venturewise_result")

if result:
    plan = result["final_plan"]
    evaluation = result.get("evaluation_metrics", {})

    settings = st.session_state.get("run_settings", {})

    st.caption(
        f"Completed run: {settings.get('provider', 'Unknown')} "
        f"| Retrieval: {settings.get('retrieval_mode', 'Unknown')}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Agents",
        evaluation.get("distinct_agent_count", 0),
    )

    col2.metric(
        "Tool calls",
        evaluation.get("total_tool_call_count", 0),
    )

    col3.metric(
        "Reflection cycles",
        evaluation.get("revision_count", 0),
    )

    col4.metric(
        "Plan sections",
        f"{evaluation.get('section_count', 0)}/7",
    )

    if plan.get("status") == "needs_review":
        st.warning(
            "Unresolved issues remain. "
            "Human review is required."
        )
    else:
        st.success("Draft ready for human review.")

    (
        strategy_tab,
        finance_tab,
        evidence_tab,
        reflection_tab,
        activity_tab,
    ) = st.tabs([
        "Business strategy",
        "Financial analysis",
        "Market evidence",
        "Reflection",
        "Agent activity",
    ])

    with strategy_tab:
        st.subheader("Executive summary")
        st.write(plan.get("executive_summary", ""))

        st.subheader("Value proposition")
        st.write(plan.get("value_proposition", ""))

        st.subheader("Business model")
        st.write(plan.get("business_model", ""))

        st.subheader("Marketing strategy")
        st.write(plan.get("marketing_strategy", ""))

        st.subheader("Implementation roadmap")
        show_items(plan.get("roadmap"))

        st.subheader("Assumptions")
        show_items(plan.get("assumptions"))

    with finance_tab:
        st.subheader("Original financial assumptions")

        original_metrics = result.get(
            "financial_metrics", {}
        )

        show_financial_metrics(original_metrics)

        st.markdown("#### Financial findings")
        show_items(plan.get("financial_findings"))

        candidate = result.get("candidate_brief")

        if candidate:
            st.divider()
            st.subheader("Hypothetical revised strategy")

            st.warning(
                "Revised costs are proposed assumptions, "
                "not independently verified estimates."
            )

            original_cost = result["brief"].get(
                "initial_costs_eur"
            )

            revised_cost = candidate.get(
                "initial_costs_eur"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Original startup costs",
                f"€{original_cost:,.2f}"
                if original_cost is not None
                else "Unknown",
            )

            col2.metric(
                "Proposed startup costs",
                f"€{revised_cost:,.2f}"
                if revised_cost is not None
                else "Unknown",
            )

            if (
                original_cost is not None
                and revised_cost is not None
            ):
                comparison = pd.DataFrame({
                    "Initial costs (€)": [
                        original_cost,
                        revised_cost,
                    ]
                }, index=["Original", "Proposed"])

                st.bar_chart(comparison)

            show_financial_metrics(
                result.get(
                    "candidate_financial_metrics", {}
                )
            )

    with evidence_tab:
        st.subheader("Market intelligence findings")
        show_items(plan.get("market_findings"))

        sources = result.get("market_sources", [])

        cited_ids = set(plan.get("evidence_ids", []))

        if not cited_ids:
            st.warning(
                "No evidence references appear in the final plan."
            )

        st.caption(
            "Retrieved sources must be checked for relevance "
            "and factual support."
        )

        for source in sources:
            source_id = source.get("source_id", "")

            cited = (
                "Referenced"
                if source_id in cited_ids
                else "Retrieved"
            )

            with st.expander(
                f"{source.get('title', source_id)} — {cited}"
            ):
                st.write("Source ID:", source_id)

                if source.get("url"):
                    st.write("URL:", source["url"])

                if source.get("published_date"):
                    st.write(
                        "Published:",
                        source["published_date"],
                    )

                st.write(source.get("text", ""))

    with reflection_tab:
        st.subheader("Critical evaluation")

        issues = plan.get("unresolved_issues", [])

        if issues:
            st.warning("Remaining unresolved issues")
            show_items(issues)
        else:
            st.info("No unresolved issues recorded.")

        st.subheader("Risk notes")
        show_items(plan.get("risk_notes"))

        st.subheader("Proposed strategy alternatives")

        candidates = result.get(
            "business_model_candidates", []
        )

        if candidates:
            for index, candidate in enumerate(
                candidates, start=1
            ):
                with st.expander(
                    f"Strategy candidate {index}"
                ):
                    st.json(candidate)
        else:
            st.info("No alternative strategy was recorded.")

        with st.expander("Reflection history"):
            st.json(result.get("revision_history", []))

    with activity_tab:
        st.subheader("Agent and tool activity")

        for index, event in enumerate(
            result.get("activity_log", []),
            start=1,
        ):
            agent = event.get("agent", "system")
            event_type = event.get("type", "event")

            with st.expander(
                f"{index}. {agent} — {event_type}"
            ):
                st.json(event)

        st.subheader("Deterministic evaluation metrics")
        st.json(evaluation)

    if plan.get("warnings"):
        st.warning(
            "Provider warnings: "
            + "; ".join(plan["warnings"])
        )

    st.download_button(
        "Download complete business plan",
        data=json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        file_name="venturewise-plan.json",
        mime="application/json",
    )


st.divider()
st.header("Experimental evaluation")

analysis_dir = (
    Path(__file__).resolve().parent
    / "experiments"
    / "analysis"
)

summary_path = analysis_dir / "configuration_summary.csv"

if summary_path.exists():
    summary = pd.read_csv(summary_path)

    st.caption(
        "Saved benchmark results across ten startup scenarios "
        "and three experimental configurations."
    )

    columns = [
        "system",
        "completed_runs",
        "mean_plan_completeness_pct",
        "mean_structured_financial_accuracy_pct",
        "evidence_present_pct",
        "mean_latency_seconds",
        "mean_total_tokens",
    ]

    st.dataframe(
        summary[columns].round(2),
        hide_index=True,
        use_container_width=True,
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Plan completeness (%)")
        st.bar_chart(
            summary.set_index("system")[
                "mean_plan_completeness_pct"
            ]
        )

        st.subheader("Evidence presence (%)")
        st.bar_chart(
            summary.set_index("system")[
                "evidence_present_pct"
            ]
        )

    with right:
        st.subheader("Mean execution time (seconds)")
        st.bar_chart(
            summary.set_index("system")[
                "mean_latency_seconds"
            ]
        )

        st.subheader("Mean token consumption")
        st.bar_chart(
            summary.set_index("system")[
                "mean_total_tokens"
            ]
        )

    st.caption(
        "Structured financial accuracy uses different output "
        "sources across configurations. Evidence ID validity "
        "does not establish factual citation support."
    )

    st.download_button(
        "Download benchmark summary",
        data=summary_path.read_bytes(),
        file_name="configuration_summary.csv",
        mime="text/csv",
    )

else:
    st.info("Benchmark analysis files are not available.")