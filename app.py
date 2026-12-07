"""Streamlit dashboard for the VentureWise planning workflow."""

import json
from pathlib import Path
import tempfile

import streamlit as st

from venturewise.lehmus import LehmusClient, LehmusError
from venturewise.models import StartupBrief
from venturewise.supervisor import Supervisor


st.set_page_config(page_title="VentureWise", page_icon="🧭", layout="wide")
st.title("🧭 VentureWise")
st.caption("Evidence-aware startup planning · LangGraph multi-agent workflow")

with st.sidebar:
    st.header("Startup brief")
    idea = st.text_area("Startup idea", "Student subscription app")
    industry = st.text_input("Industry", "Education technology")
    target_market = st.text_input("Target market", "University students in Finland")
    budget = st.number_input("Available budget (€)", min_value=0.0, value=10000.0, step=500.0)
    initial_costs = st.number_input("Estimated initial costs (€)", min_value=0.0, value=8000.0, step=500.0)
    monthly_price = st.number_input("Monthly price per customer (€)", min_value=0.0, value=10.0)
    variable_cost = st.number_input("Monthly variable cost per customer (€)", min_value=0.0, value=2.0)
    fixed_costs = st.number_input("Monthly fixed costs (€)", min_value=0.0, value=1000.0, step=100.0)
    expected_customers = st.number_input(
        "Expected monthly customers (your assumption)", min_value=0, value=100, step=10
    )
    provider = st.radio("Model provider", ("Offline mock", "Lehmus live"))
    uploads = st.file_uploader(
        "Optional evidence (.txt / .md)", type=("txt", "md"), accept_multiple_files=True
    )
    generate = st.button("Generate plan", type="primary", use_container_width=True)

st.info("Use cited sources for market claims. The built-in retriever is lexical; always inspect the source passages.")

if generate:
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
        client = LehmusClient() if provider == "Lehmus live" else None
        with tempfile.TemporaryDirectory(prefix="venturewise-") as temp_dir:
            knowledge_dir = Path(temp_dir) / "knowledge"
            knowledge_dir.mkdir()
            for upload in uploads or []:
                safe_name = Path(upload.name).name
                (knowledge_dir / safe_name).write_bytes(upload.getvalue())
            with st.spinner("Agents are preparing and reviewing the draft…"):
                state = Supervisor(
                    client=client,
                    knowledge_dir=str(knowledge_dir),
                    max_revisions=1,
                ).run(brief)
        st.session_state["venturewise_result"] = state.to_dict()
    except (ValueError, LehmusError) as exc:
        st.error(str(exc))

result = st.session_state.get("venturewise_result")
if result:
    plan = result["final_plan"]
    st.subheader(plan["executive_summary"])
    if plan["status"] == "needs_review":
        st.warning("This draft has unresolved issues; review evidence and assumptions before relying on it.")
    else:
        st.success("Draft ready for human review.")

    left, right = st.columns(2)
    with left:
        st.markdown("### Strategy")
        st.markdown(f"**Value proposition:** {plan['value_proposition']}")
        st.markdown(f"**Business model:** {plan['business_model']}")
        st.markdown(f"**Marketing:** {plan['marketing_strategy']}")
        st.markdown("**Roadmap**")
        for item in plan["roadmap"]:
            st.markdown(f"- {item}")
    with right:
        st.markdown("### Financial checks")
        st.json(plan["financial_metrics"])
        st.markdown("### Market findings")
        for finding in plan["market_findings"]:
            st.markdown(f"- {finding}")

    if plan["evidence_ids"]:
        st.markdown("### Retrieved source references")
        st.dataframe(result["market_sources"], hide_index=True, use_container_width=True)
    else:
        st.warning("No source evidence was retrieved. Market conclusions remain unverified.")
    if plan["assumptions"]:
        st.markdown("### Assumptions")
        for assumption in plan["assumptions"]:
            st.markdown(f"- {assumption}")
    if plan["unresolved_issues"] or plan["risk_notes"]:
        st.markdown("### Critic feedback / unresolved issues")
        for issue in plan["unresolved_issues"] + plan["risk_notes"]:
            st.markdown(f"- {issue}")
    if plan["warnings"]:
        st.warning("Provider warnings: " + "; ".join(plan["warnings"]))

    st.markdown("### Deterministic evaluation metrics")
    st.json(result["evaluation_metrics"])

    with st.expander("Agent and tool activity"):
        st.json(result["activity_log"])
    st.download_button(
        "Download plan JSON",
        data=json.dumps(result, indent=2, ensure_ascii=False),
        file_name="venturewise-plan.json",
        mime="application/json",
    )