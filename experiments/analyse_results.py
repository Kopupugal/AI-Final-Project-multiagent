"""Analyse and visualise the VentureWise benchmark results."""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("experiments/results")
OUTPUT_DIR = Path("experiments/analysis")

CONFIG_NAMES = {
    "A": "Single agent",
    "B": "Multi-agent",
    "C": "Full VentureWise",
}


def load_results():
    rows = []

    for path in sorted(RESULTS_DIR.glob("S*.json")):
        result = json.loads(path.read_text())
        metrics = dict(result["common_metrics"])

        metrics["case_id"] = result["case_id"]
        metrics["model"] = result["model"]

        rows.append(metrics)

    return pd.DataFrame(rows)


def summarise_results(df):
    rows = []

    for config in ["A", "B", "C"]:
        group = df[df["configuration"] == config]

        over_budget = group[
            group["original_budget_status"] == "over_budget"
        ]

        total_calls = group["native_tool_calls"].sum()
        successful_calls = group[
            "successful_native_tool_calls"
        ].sum()

        complete_usage = group[
            group["usage_complete"] == True
        ]

        rows.append({
            "configuration": config,
            "system": CONFIG_NAMES[config],
            "completed_runs": len(group),
            "mean_plan_completeness_pct":
                group["plan_completeness"].mean() * 100,
            "mean_structured_financial_accuracy_pct":
                group["financial_accuracy"].mean() * 100,
            "financial_accuracy_assessed_runs":
                group["financial_accuracy"].count(),
            "evidence_present_pct":
                group["evidence_present"].mean() * 100,
            "total_valid_evidence_ids":
                group["valid_evidence_count"].sum(),
            "total_invalid_evidence_ids":
                group["invalid_evidence_count"].sum(),
            "original_over_budget_cases": len(over_budget),
            "budget_overruns_resolved":
                over_budget["budget_overrun_resolved"].sum(),
            "budget_resolution_pct":
                over_budget["budget_overrun_resolved"].mean() * 100,
            "mean_latency_seconds":
                group["latency_seconds"].mean(),
            "median_latency_seconds":
                group["latency_seconds"].median(),
            "mean_total_tokens":
                complete_usage["total_tokens"].mean(),
            "total_tokens":
                complete_usage["total_tokens"].sum(),
            "complete_usage_runs": len(complete_usage),
            "mean_agent_count":
                group["agent_count"].mean(),
            "mean_revision_count":
                group["revision_count"].mean(),
            "total_native_tool_calls": total_calls,
            "successful_native_tool_calls": successful_calls,
            "failed_native_tool_calls":
                group["failed_native_tool_calls"].sum(),
            "native_tool_success_pct":
                successful_calls / total_calls * 100
                if total_calls else None,
        })

    return pd.DataFrame(rows)


def create_chart(summary, column, title, ylabel, filename,
                 percentage=False):

    values = summary[column]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        summary["system"],
        values,
        color=["#64748b", "#3b82f6", "#16a34a"],
        width=0.6,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if percentage:
        ax.set_ylim(0, 115)
    elif values.notna().any():
        ax.set_ylim(0, max(1, values.max() * 1.2))

    for bar, value in zip(bars, values):
        if pd.notna(value):
            label = (
                f"{value:.1f}%"
                if percentage
                else f"{value:,.1f}"
            )

            ax.annotate(
                label,
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
            )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()

    assert len(df) == 30, "Expected 30 benchmark results."

    assert not df.duplicated(
        subset=["case_id", "configuration"]
    ).any(), "Duplicate experiments found."

    assert df["model"].nunique() == 1, "Different models detected."

    for config in ["A", "B", "C"]:
        assert len(df[df["configuration"] == config]) == 10

    summary = summarise_results(df)

    df.to_csv(
        OUTPUT_DIR / "individual_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "configuration_summary.csv",
        index=False,
    )

    budget_cases = df[
        df["original_budget_status"] == "over_budget"
    ]

    budget_cases[[
        "case_id",
        "configuration",
        "original_budget_status",
        "candidate_initial_costs_eur",
        "candidate_budget_status",
        "budget_overrun_resolved",
    ]].to_csv(
        OUTPUT_DIR / "budget_comparison.csv",
        index=False,
    )

    charts = [
        (
            "mean_plan_completeness_pct",
            "Business Plan Completeness",
            "Mean completeness (%)",
            "01_plan_completeness.png",
            True,
        ),
        (
            "mean_structured_financial_accuracy_pct",
            "Structured Financial Output Accuracy",
            "Mean accuracy (%)",
            "02_financial_accuracy.png",
            True,
        ),
        (
            "budget_resolution_pct",
            "Hypothetical Budget Overrun Resolution",
            "Resolved over-budget cases (%)",
            "03_budget_resolution.png",
            True,
        ),
        (
            "evidence_present_pct",
            "Evidence Reference Presence",
            "Plans with evidence references (%)",
            "04_evidence_presence.png",
            True,
        ),
        (
            "mean_latency_seconds",
            "Execution Latency",
            "Mean execution time (seconds)",
            "05_latency.png",
            False,
        ),
        (
            "mean_total_tokens",
            "LLM Token Consumption",
            "Mean total tokens",
            "06_token_consumption.png",
            False,
        ),
        (
            "total_native_tool_calls",
            "Native LLM Tool Calls",
            "Total tool calls",
            "07_tool_calls.png",
            False,
        ),
        (
            "mean_revision_count",
            "Iterative Reflection",
            "Mean revision cycles",
            "08_revision_count.png",
            False,
        ),
    ]

    for chart in charts:
        create_chart(summary, *chart)

    print("\nBENCHMARK ANALYSIS")
    print("=" * 60)

    print(summary.round(2).to_string(index=False))

    print("\nTOTAL COMPLETED RUNS:", len(df))

    print(
        "TOTAL EXECUTION TIME (MINUTES):",
        round(df["latency_seconds"].sum() / 60, 2),
    )

    print(
        "TOTAL RECORDED TOKENS:",
        df.loc[
            df["usage_complete"] == True,
            "total_tokens",
        ].sum(),
    )

    print("\nAnalysis files saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()