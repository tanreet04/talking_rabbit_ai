## Project Overview

Talking Rabbitt is an AI-powered conversational analytics prototype that turns natural language questions into actionable insights on top of tabular data.

Business users can upload a CSV file, ask questions such as “Which region has the highest revenue?” or “Who is the top sales representative?”, and immediately receive:

- **A clear, human-readable explanation** of the analysis.
- **An automatically generated visualization** (bar/line chart).
- **A concise AI-generated insight** summarising the key takeaway.

The goal of this prototype is to demonstrate how large language models can act as an intelligent “analytics layer” on top of existing data stacks, making self‑service analysis more accessible to non‑technical stakeholders.

> **Note**: This is a prototype for exploration and evaluation. Always validate results before using them in production or decision‑making.

---

## Problem Statement

Many organizations store critical business data in spreadsheets and CSV exports from BI tools or transactional systems. However:

- **Non-technical users struggle to write formulas or SQL** to answer even simple questions.
- **Analysts are overloaded with ad-hoc requests**, becoming a bottleneck for decision‑making.
- Traditional dashboards are **static and rigid**, forcing users to adapt to pre‑built views instead of asking ad‑hoc questions.

There is a clear need for a lightweight, conversational interface that lets users ask questions in plain language and receive trustworthy, data‑backed answers.

---

## Solution

Talking Rabbitt provides a **conversational analytics interface** on top of CSV datasets:

- The user **uploads a CSV file**.
- The application **profiles the dataset** and sends a compact schema to an AI model.
- The AI model translates the natural language question into a **structured “analysis plan”**:
  - Which column to **group by**.
  - Which metric column to **aggregate**.
  - Which **aggregation function** to use (e.g. sum, mean, max).
  - What **chart type** is most appropriate (bar, line, none).
- A Python engine then executes this plan using **pandas** and renders charts with **Plotly**, returning:
  - A tabular **aggregated result**.
  - A **visualization** based on the plan.
  - A short, **AI-generated insight sentence** (e.g. “West region currently contributes the highest revenue.”).

If the OpenAI API is not available, Talking Rabbitt falls back to a **rule‑based parser** that can still answer common business questions such as total revenue, revenue by region, and top sales representative.

---

## Features

- **Conversational interface**
  - Ask questions about your data in plain English.
  - Receive human‑readable explanations, not just numbers.

- **CSV upload and data preview**
  - Drag‑and‑drop CSV upload.
  - Preview first rows, column types, and non‑null counts.

- **AI‑driven analysis planning**
  - OpenAI LLM converts questions into a structured analysis plan (group‑by, aggregation, chart type).
  - Plan is executed by a deterministic pandas + Plotly pipeline.

- **Automated visualizations**
  - Bar/line charts automatically generated from aggregated data.
  - Charts sized for quick exploration in the browser.

- **Insight generator**
  - One‑line, high‑level takeaways based on the top segments (e.g. top region, product, or sales rep).

- **Rule‑based fallback**
  - If the LLM is unavailable, a keyword‑based parser powered by pandas still supports:
    - Total revenue.
    - Revenue by region.
    - Highest revenue region.
    - Revenue by product.
    - Top sales representative.

- **Suggested questions**
  - Curated example questions shown after each analysis to help users explore deeper.

---

## Tech Stack

- **Frontend / UI**
  - **Streamlit** – rapid web UI for data apps and prototypes.

- **Data processing**
  - **pandas** – filtering, aggregation, grouping, and summarisation of tabular data.

- **Visualization**
  - **Plotly Express** – interactive bar/line charts for aggregated views.

- **AI & orchestration**
  - **OpenAI API** (Chat Completions) – converts natural language questions to structured analysis instructions.
  - Custom **AIQueryEngine** – orchestrates schema extraction, LLM calls, pandas execution, Plotly chart creation, and insight generation.
  - Rule‑based **fallback parser** for robust operation without external APIs.

- **Runtime**
  - **Python 3.10+** (recommended).

---

## How to Run Locally

### 1. Clone or copy the project

Place the project on your machine, for example:

```bash
cd talking-rabbitt-ai
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure OpenAI

Set the `OPENAI_API_KEY` environment variable to your OpenAI API key.

On **Windows (PowerShell)**:

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

On **macOS / Linux (bash/zsh)**:

```bash
export OPENAI_API_KEY="sk-..."
```

Optionally, configure a preferred model:

```bash
export OPENAI_MODEL="gpt-4.1-mini"
```

> If `OPENAI_API_KEY` is not set or the API is unreachable, the app will automatically fall back to the rule‑based parser.

### 5. Run the Streamlit app

From inside the `talking-rabbitt-ai` folder:

```bash
streamlit run app.py
```

Open the URL shown in your terminal (usually `http://localhost:8501`) in your browser.

---

## Deployment Instructions

You can deploy Talking Rabbitt like any other Streamlit application. A typical workflow is:

1. **Containerize (optional but recommended)**
   - Create a `Dockerfile` that:
     - Uses a Python base image.
     - Copies `talking-rabbitt-ai/` into the container.
     - Installs dependencies from `requirements.txt`.
     - Exposes the Streamlit port (default `8501`).
     - Runs `streamlit run app.py`.

2. **Configure environment variables**
   - Set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`) as environment variables in your deployment platform:
     - Cloud container service (e.g. Azure Container Apps, AWS ECS, Google Cloud Run).
     - PaaS providers that support Streamlit or generic Python web apps.

3. **Choose a hosting platform**
   - **Streamlit Community Cloud** – for quick demos and internal POCs.
   - **Cloud Run / ECS / App Service** – for more controlled, scalable deployments.

4. **Secure the endpoint (optional for POC)**
   - Add authentication or network restrictions if exposing to external users.
   - Consider rate limits and cost monitoring for OpenAI API usage.

> For a quick proof‑of‑concept, Streamlit Community Cloud or any basic container platform is usually sufficient.

---

## Example Questions

Once the app is running and a CSV (e.g. `sample_sales.csv`) is uploaded, you can try:

- **Revenue & performance**
  - “What is the total revenue?”
  - “Show revenue by region.”
  - “Which region has the highest revenue?”
  - “Show revenue by product.”
  - “Which product sells the most?”

- **Sales representatives**
  - “Who is the top sales representative?”
  - “Which sales rep generates the most revenue?”

- **Trends and breakdowns** *(if your dataset includes dates and categories)*
  - “Show the monthly sales trend.”
  - “Compare revenue between hardware and software products.”
  - “Which category is growing the fastest?”

These examples are surfaced in the UI as **suggested follow‑up questions** after each analysis.

---

## Future Improvements

- **Richer analysis primitives**
  - Support multiple metrics and multiple group‑by dimensions.
  - Add cohort analysis, retention curves, and funnel metrics for applicable datasets.

- **Better natural language understanding**
  - Allow more complex, multi‑part questions.
  - Incorporate few‑shot examples and prompt tuning for domain‑specific analytics.

- **Explainability & traceability**
  - Show the exact analysis plan and query logic in a more user‑friendly way.
  - Provide confidence indicators or guards for low‑data scenarios.

- **Data connectors**
  - Connect directly to databases, data warehouses, or BI exports instead of only CSV.
  - Add support for scheduled data refreshes.

- **Collaboration features**
  - Save and share analyses, including prompts, charts, and insights.
  - Export results to PDF/PowerPoint or embed them in existing dashboards.

- **Production hardening**
  - Add authentication and role‑based access control.
  - Centralise configuration and secrets management.
  - Add monitoring for latency, error rates, and API usage.

Talking Rabbitt is intentionally scoped as a prototype, but the architecture is designed to evolve into a production‑ready conversational analytics layer over time. 