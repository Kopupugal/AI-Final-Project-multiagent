# VentureWise

VentureWise is a multi-agent AI system developed for the AI Engineering course at the University of Oulu.

The idea behind this project is to help users develop a business plan from a startup idea, target market and available budget. The system uses different agents to research the market, calculate financial estimates, identify problems and improve the proposed business strategy.

## 1. How the system works

The project uses LangGraph to coordinate four agents:

- **Business Strategy and Supervisor:** Manages the workflow, assigns tasks to other agents and prepares the final business plan.
- **Market Intelligence:** Retrieves relevant information from the knowledge base and analyses the target market.
- **Financial Planning:** Calculates startup costs, budget compliance, break-even points and financial scenarios using Python tools.
- **Critical Evaluation:** Reviews the findings, identifies problems and requests revisions when necessary.

The agents share information through a common state. The supervisor can request further analysis or propose changes to the original strategy based on feedback from the critic.

The number of reflection cycles is limited to prevent the workflow from continuing indefinitely.

## 2. Installation

Python 3.11 is recommended.

Create and activate a virtual environment from the project directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```sh
python -m pip install -r requirements-dev.txt
```

The main dependencies are LangGraph, Streamlit, Sentence Transformers, ChromaDB, Pandas and Matplotlib.

## 3. Running the project offline

The project can be tested without an API key using the offline mock provider.

```sh
python -m venturewise \
  --idea "Student subscription app" \
  --industry "Education technology" \
  --target-market "University students in Finland" \
  --budget-eur 10000 \
  --initial-costs-eur 8000 \
  --monthly-price-eur 10 \
  --variable-cost-eur 2 \
  --monthly-fixed-cost-eur 1000 \
  --expected-monthly-customers 100
```

The output is a JSON object containing the business plan, financial calculations, assumptions, evaluation metrics and agent activity.

Offline mode is mainly intended for testing the workflow and financial tools. It does not use a live language model.

To see all available arguments:

```sh
python -m venturewise --help
```

## 4. Running with Lehmus

The live version uses the University of Oulu Lehmus AI service with the Gemma 4 31B model.

Connect to the university network or VPN before running the live version.

Create a local environment file:

```sh
cp .env.example .env
```

Add your Lehmus API key to the `.env` file. Do not upload this file to GitHub or share the API key.

Run the live version using:

```sh
python -m venturewise \
  --provider lehmus \
  --retrieval-mode semantic \
  --max-revisions 2 \
  --idea "Student subscription app" \
  --industry "Education technology" \
  --target-market "University students in Finland" \
  --budget-eur 10000 \
  --initial-costs-eur 15000 \
  --monthly-price-eur 10 \
  --variable-cost-eur 2 \
  --monthly-fixed-cost-eur 1000 \
  --expected-monthly-customers 100
```

In this example, the estimated startup costs exceed the available budget. The agents can identify this problem and propose a revised strategy.

The live model can select and call financial tools. The actual calculations are performed using Python functions rather than relying only on the language model.

## 5. Knowledge base and retrieval

The `knowledge/` directory contains 12 reference documents covering topics such as Finnish higher education, student finances, digital education, business registration, startup funding and competitors.

Two retrieval methods are supported:

- Lexical retrieval using keyword matching and ranking.
- Semantic retrieval using Sentence Transformers and ChromaDB.

The semantic retriever uses the `all-MiniLM-L6-v2` embedding model. The model may need to be downloaded when semantic retrieval is used for the first time.

Additional text and Markdown documents can be added to the knowledge directory.

Example:

```text
# Source title
URL: https://example.org/report
Published: 2026-01-15

Relevant information from the source.
```

Retrieved passages include source identifiers and available source metadata. These references can be inspected in the dashboard.

The current knowledge base mainly focuses on Finnish education technology. Other industries may require additional documents to produce relevant market findings.

## 6. Streamlit dashboard

Start the dashboard with:

```sh
python -m streamlit run app.py
```

Open the local address displayed in the terminal.

The dashboard allows users to enter their startup idea, budget, estimated costs and customer assumptions.

Users can also select the model provider, retrieval method, maximum number of reflection cycles and additional knowledge documents.

The results are divided into five tabs:

- Business strategy
- Financial analysis
- Market evidence
- Reflection
- Agent activity

The financial analysis tab displays the original financial assumptions and revised financial estimates when an alternative strategy is available.

The dashboard also displays the saved benchmark results and allows users to download the business plan as a JSON file.

## 7. Experimental evaluation

Three configurations were tested to compare the different approaches.

| Configuration | Description |
|---|---|
| A | Single-agent baseline with financial tools |
| B | Multi-agent system without knowledge augmentation or iterative reflection |
| C | Full VentureWise system with semantic retrieval and iterative reflection |

Ten startup scenarios were used for each configuration, giving a total of 30 completed experiments.

### Results

| Metric | A | B | C |
|---|---:|---:|---:|
| Completed runs | 10 | 10 | 10 |
| Plan completeness | 89.99% | 100% | 100% |
| Structured financial accuracy | 96.67% | 100% | 100% |
| Evidence presence | 0% | 0% | 100% |
| Budget overruns resolved | 2/2 | 0/2 | 2/2 |
| Average execution time | 43.34 s | 64.67 s | 142.91 s |
| Average tokens | 4,398 | 8,294 | 30,333 |
| Average reflection cycles | 0 | 0 | 1.3 |

The multi-agent configurations produced more complete business plans. Configuration C also included evidence references in all ten scenarios.

However, the full system required more execution time and tokens. The single-agent baseline was faster and also managed to propose solutions to both budget-overrun cases.

One experiment failed because of a connection problem with Lehmus and was completed successfully after retrying.

### Running the experiments

```sh
python -m experiments.benchmark
```

Existing results are skipped automatically.

To run a particular scenario and configuration:

```sh
python -m experiments.benchmark --cases S01 --configs C
```

To generate the comparison tables and charts:

```sh
python -m experiments.analyse_results
```

The final results are stored in `experiments/results/`. The comparison tables and charts are stored in `experiments/analysis/`.

Earlier pilot results are stored separately in `experiments/pilot_original/`.

## 8. Project structure

```text
VentureWise/
├── venturewise/
│   ├── __init__.py
│   ├── __main__.py
│   ├── agents.py
│   ├── supervisor.py
│   ├── models.py
│   ├── tools.py
│   ├── lehmus.py
│   ├── retrieval.py
│   ├── semantic_retrieval.py
│   └── evaluation.py
├── experiments/
│   ├── baseline.py
│   ├── benchmark.py
│   ├── metrics.py
│   ├── analyse_results.py
│   ├── test_cases.json
│   ├── results/
│   ├── pilot_original/
│   └── analysis/
├── knowledge/
├── tests/
├── app.py
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── README.md
```

## 9. Testing

Run the unit tests using:

```sh
python -m unittest discover -s tests -v
```

The tests cover financial calculations, input validation, retrieval and supervisor workflow behaviour.

Both offline and live dashboard execution have also been tested.

## 10. Limitations

This project was developed as a course prototype and is not intended to replace professional business or financial advice.

Some limitations of the current implementation are:

- The knowledge base covers a limited number of topics and does not retrieve live information from the internet.
- Retrieved source identifiers do not guarantee that every generated claim is supported by the source.
- Financial projections depend on the assumptions entered by the user.
- Revised startup costs are hypothetical and require further investigation.
- Financial accuracy is measured using LLM-reported values for Configuration A and deterministic financial outputs for Configurations B and C.
- The experiments do not separately measure the effects of semantic retrieval and reflection.
- Each configuration was tested once per scenario, so variation between repeated runs was not measured.
- Human assessment of strategy quality and factual citation support has not been completed.
- The live version depends on the availability of the Lehmus service.

The generated business plans should be treated as starting points for further research rather than final business decisions.
