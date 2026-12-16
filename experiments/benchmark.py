"""Run the three VentureWise experimental configurations."""

import argparse
import json
import tempfile
import time

from pathlib import Path

from experiments.baseline import run_baseline
from experiments.metrics import evaluate_experiment
from venturewise.models import StartupBrief
from venturewise.lehmus import LehmusClient
from venturewise.supervisor import Supervisor


RESULTS = Path("experiments/results")


def run_configuration(configuration, brief, client):

    client.reset_usage()

    start = time.perf_counter()

    if configuration == "A":
        result = run_baseline(brief, client)

    elif configuration == "B":
        with tempfile.TemporaryDirectory() as directory:
            supervisor = Supervisor(
                client=client,
                knowledge_dir=directory,
                retrieval_mode="lexical",
                max_revisions=0,
            )

            state = supervisor.run(brief)
            result = state.to_dict()

    elif configuration == "C":
        supervisor = Supervisor(
            client=client,
            knowledge_dir="knowledge",
            retrieval_mode="semantic",
            max_revisions=2,
        )

        state = supervisor.run(brief)
        result = state.to_dict()

    else:
        raise ValueError("Unknown configuration.")

    result["configuration"] = configuration
    result["model"] = client.model
    result["usage"] = dict(client.total_usage)
    result["usage_complete"] = (
        client.total_usage["response_count"] > 0
        and client.total_usage["responses_without_usage"] == 0
    )
    result["latency_seconds"] = round(
        time.perf_counter() - start, 3
    )

    result["common_metrics"] = evaluate_experiment(
    result,
    brief,
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--configs",
        nargs="+",
        choices=["A", "B", "C"],
        default=["A", "B", "C"],
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    with open("experiments/test_cases.json") as file:
        cases = json.load(file)

    if args.cases:
        cases = [
            case for case in cases
            if case["case_id"] in args.cases
        ]

    if not cases:
        raise ValueError("No matching benchmark cases.")

    client = LehmusClient(timeout=180)

    completed = 0
    failed = 0
    skipped = 0

    total = len(cases) * len(args.configs)

    for case in cases:

        case_id = case["case_id"]
        brief = StartupBrief(**case["brief"])

        for configuration in args.configs:

            filename = f"{case_id}_{configuration}.json"
            path = RESULTS / filename

            if path.exists() and not args.overwrite:
                skipped += 1
                print("Skipping:", filename, flush=True)
                continue

            print(
                f"\nRunning {case_id} / {configuration}",
                flush=True,
            )

            try:
                result = run_configuration(
                    configuration,
                    brief,
                    client,
                )

                result["case_id"] = case_id

                temporary_path = path.with_suffix(".tmp")

                temporary_path.write_text(
                    json.dumps(
                        result,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                temporary_path.replace(path)

                completed += 1

                print(
                    "Completed:",
                    filename,
                    "| Seconds:",
                    result["latency_seconds"],
                    flush=True,
                )

            except Exception as error:

                failed += 1

                print(
                    "Failed:",
                    filename,
                    "|",
                    str(error),
                    flush=True,
                )

    print("\nBENCHMARK SUMMARY")
    print("Requested runs:", total)
    print("Completed:", completed)
    print("Skipped:", skipped)
    print("Failed:", failed)


if __name__ == "__main__":
    main()
