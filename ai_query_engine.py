"""
ai_query_engine.py
------------------

Hybrid "AI query engine" for the Talking Rabbitt prototype.

There are two layers:

1. LLM planner (OpenAI)
   - Interprets the user's natural language question.
   - Produces a small, structured JSON "analysis plan" with:
       * which column to group by
       * which metric/column to aggregate
       * which aggregation to use
       * which chart type to generate
   - This plan is then executed with pandas and Plotly.

2. Rule-based fallback
   - If OpenAI is not available (no API key, import error, request failure),
     we fall back to a simple rule-based parser using keyword matching.
   - This ensures the app still works in offline / limited environments.

The main entry point used by the Streamlit app is:

    AIQueryEngine.answer_question(df, question) -> AnalysisResult

For convenience and testing, a lower-level function is also exposed:

    analyze_question(question, df) -> dict

which always returns the simple structured dict:

    {
      "answer": "...",
      "chart_type": "bar",
      "data": aggregated_dataframe
    }
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px

try:
    # OpenAI Python SDK v1.x style import
    from openai import OpenAI
except Exception:  # pragma: no cover - import may fail if package missing
    OpenAI = None  # type: ignore


# ---------------------------------------------------------------------------
# High-level result object used by the Streamlit app
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """
    Rich result returned to the UI layer.

    - answer_markdown: human-readable explanation of the analysis
    - figure: optional Plotly figure (bar/line chart) for visualization
    - insight: one-line, high-level takeaway derived from the analysis
    - debug_plan: the structured "analysis plan" used to drive pandas
                  (can come from the LLM or the rule-based layer)
    """

    answer_markdown: str
    figure: Optional[Any] = None
    insight: Optional[str] = None
    debug_plan: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# OpenAI + pandas engine
# ---------------------------------------------------------------------------


class AIQueryEngine:
    """
    Orchestrates:
      - OpenAI LLM (for planning)
      - pandas (for execution)
      - Plotly (for visualization)
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4.1-mini") -> None:
        # Allow the API key to come from env if not passed explicitly
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model

        if OpenAI is not None and self.api_key:
            # LLM is available
            self.client = OpenAI(api_key=self.api_key)
        else:
            # LLM is not available; we'll fall back to rule-based logic
            self.client = None

    # Public API used by the Streamlit app
    def answer_question(self, df: pd.DataFrame, question: str) -> AnalysisResult:
        """
        Main entry point.

        1. If OpenAI is available:
             - Build a compact description of the dataset.
             - Ask the LLM to return a JSON "analysis plan".
             - Execute that plan with pandas.
        2. If anything goes wrong, or OpenAI is unavailable:
             - Fall back to the rule-based analyzer.
        """
        if self.client is not None:
            try:
                schema = self._build_schema(df)
                plan = self._ask_model_for_plan(schema, question)
                result_df, answer_md = self._execute_plan(df, plan)
                figure = self._build_figure(result_df, plan)
                insight = self._generate_insight(result_df, plan)

                return AnalysisResult(
                    answer_markdown=answer_md,
                    figure=figure,
                    insight=insight,
                    debug_plan=plan,
                )
            except Exception:
                # If anything in the LLM path fails, we fall back gracefully.
                pass

        # Fallback: rule-based parsing (does not require OpenAI)
        rb = analyze_question(question, df)
        result_df = rb["data"]
        answer_md = rb["answer"]
        
        # Simple default bar chart from the aggregated DataFrame
        fig = None
        if not result_df.empty and result_df.shape[1] >= 2:
            x_col = result_df.columns[0]
            y_col = result_df.columns[1]
            if pd.api.types.is_numeric_dtype(result_df[y_col]):
                fig = px.bar(result_df, x=x_col, y=y_col)
        
        # Generate a concise insight from the aggregated data (if possible)
        insight = self._generate_insight(result_df, {"strategy": "rule_based"})

        return AnalysisResult(
            answer_markdown=answer_md + "\n\n_(Using rule-based fallback parser.)_",
            figure=fig,
            insight=insight,
            debug_plan={"strategy": "rule_based"},
        )

    # ------------------------------------------------------------------
    # LLM planning layer
    # ------------------------------------------------------------------

    def _build_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Build a lightweight schema summary to send to the LLM.
        """
        return {
            "row_count": int(df.shape[0]),
            "columns": [
                {
                    "name": str(col),
                    "dtype": str(dtype),
                    "example_values": df[col].dropna().unique().tolist()[:5],
                }
                for col, dtype in zip(df.columns, df.dtypes)
            ],
        }

    def _ask_model_for_plan(self, schema: Dict[str, Any], question: str) -> Dict[str, Any]:
        """
        Ask the LLM to convert a natural-language question into a
        structured "analysis plan".

        The plan is deliberately small and constrained so we can safely
        execute it with pandas.
        """
        system_msg = {
            "role": "system",
            "content": (
                "You are a data analysis planner. "
                "Given a tabular dataset schema and a natural language question, "
                "you must output ONLY a small JSON object describing how to analyze the data.\n"
                "Do NOT answer in natural language, only JSON.\n"
                "Use only column names that exist in the schema.\n"
            ),
        }

        user_msg = {
            "role": "user",
            "content": (
                "DATA SCHEMA:\n"
                f"{json.dumps(schema, indent=2)}\n\n"
                f"QUESTION:\n{question}\n\n"
                "Return a JSON object with this structure:\n"
                "{\n"
                '  "group_by": "<column name or null>",\n'
                '  "metric_column": "<numeric column to aggregate or null>",\n'
                '  "aggregation": "sum | mean | count | max | min | none",\n'
                '  "chart_type": "bar | line | none",\n'
                '  "title": "<short title for the chart>",\n'
                '  "explanation": "<1-2 sentence explanation of the analysis>"\n'
                "}\n"
                "If something is not applicable, use null.\n"
                "Remember: respond with JSON only, no extra text."
            ),
        }

        response = self.client.chat.completions.create(  # type: ignore[union-attr]
            model=self.model,
            messages=[system_msg, user_msg],
        )

        content = response.choices[0].message.content or "{}"
        try:
            plan = json.loads(content)
        except json.JSONDecodeError:
            # Try to salvage JSON between the first '{' and last '}'.
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                plan = json.loads(content[start : end + 1])
            else:
                raise

        return plan

    # ------------------------------------------------------------------
    # Plan execution layer (pandas + Plotly)
    # ------------------------------------------------------------------

    def _execute_plan(
        self,
        df: pd.DataFrame,
        plan: Dict[str, Any],
    ) -> Tuple[pd.DataFrame, str]:
        """
        Execute the analysis plan using pandas.

        - If group_by and metric_column are present, we run a groupby aggregation.
        - Otherwise, we compute a single aggregated metric or show a quick summary.
        """
        group_by = plan.get("group_by")
        metric_col = plan.get("metric_column")
        agg = (plan.get("aggregation") or "none").lower()

        if group_by and group_by in df.columns and metric_col and metric_col in df.columns:
            if agg not in {"sum", "mean", "count", "max", "min"}:
                agg = "sum"

            grouped = (
                df.groupby(group_by)[metric_col]
                .agg(agg)
                .reset_index(name=f"{agg}_{metric_col}")
                .sort_values(f"{agg}_{metric_col}", ascending=False)
            )

            explanation = plan.get(
                "explanation",
                f"{agg.title()} of '{metric_col}' grouped by '{group_by}'.",
            )

            text = (
                f"**Analysis**: {explanation}\n\n"
                "Top rows of the aggregated data:\n\n"
                f"{grouped.head(10).to_markdown(index=False)}"
            )
            return grouped, text

        # No group-by: compute a single metric or give a quick summary
        if metric_col and metric_col in df.columns and agg in {"sum", "mean", "count", "max", "min"}:
            series = df[metric_col]
            if agg == "count":
                value = series.count()
            else:
                value = getattr(series, agg)()
            result = pd.DataFrame(
                {"metric": [f"{agg}({metric_col})"], "value": [value]}
            )
            explanation = plan.get(
                "explanation",
                f"{agg.title()} of '{metric_col}' over the entire dataset.",
            )
            text = f"**Analysis**: {explanation}\n\n**Result**: `{value}`"
            return result, text

        # Fallback: simple describe() summary
        desc = df.describe(include="all", datetime_is_numeric=True).transpose()
        text = (
            "The AI plan was incomplete, so here's a basic statistical summary "
            "of the dataset:\n\n"
            f"{desc.to_markdown()}"
        )
        return desc.reset_index(), text

    def _build_figure(self, result_df: pd.DataFrame, plan: Dict[str, Any]):
        """
        Build a Plotly figure according to the plan's chart_type.
        """
        chart_type = (plan.get("chart_type") or "none").lower()
        if chart_type == "none":
            return None

        if result_df.shape[1] < 2:
            return None

        x_col = result_df.columns[0]
        y_col = result_df.columns[1]

        if not pd.api.types.is_numeric_dtype(result_df[y_col]):
            return None

        if chart_type == "line":
            fig = px.line(result_df, x=x_col, y=y_col)
        else:
            # Default to bar chart
            fig = px.bar(result_df, x=x_col, y=y_col)

        fig.update_layout(
            title=plan.get("title") or None,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        return fig

    # ------------------------------------------------------------------
    # Insight generation
    # ------------------------------------------------------------------

    def _generate_insight(
        self,
        result_df: pd.DataFrame,
        plan: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Generate a short, human-readable insight from the aggregated data.

        Strategy:
          - If the result has at least two columns and the second is numeric,
            we treat the first column as the "category" and the second as
            the "metric".
          - We then identify the top category and (optionally) its share
            of the total metric to produce a sentence like:

                "West region currently contributes the highest revenue
                 at around 42.5% of the total."
        """
        if result_df is None or result_df.empty or result_df.shape[1] < 2:
            return None

        x_col = result_df.columns[0]
        y_col = result_df.columns[1]

        if not pd.api.types.is_numeric_dtype(result_df[y_col]):
            return None

        ordered = result_df.sort_values(y_col, ascending=False)
        top_row = ordered.iloc[0]
        total = result_df[y_col].sum()
        top_value = float(top_row[y_col])

        label = str(top_row[x_col])
        metric_name = str(y_col)

        if total > 0:
            share = 100.0 * top_value / total
            return (
                f"{label} currently has the highest {metric_name}, "
                f"contributing approximately {share:.1f}% of the total."
            )

        return f"{label} currently has the highest {metric_name} in the dataset."


# ---------------------------------------------------------------------------
# Rule-based fallback logic (reused from previous version)
# ---------------------------------------------------------------------------


def _detect_revenue_column(df: pd.DataFrame) -> Optional[str]:
    """
    Try to find a column that represents revenue.

    We use a few common name patterns:
      - 'revenue', 'total_revenue', 'sales', 'amount'
    Matching is case-insensitive.
    """
    candidate_names = ["revenue", "total_revenue", "sales", "amount"]

    lower_map = {col.lower(): col for col in df.columns}
    for name in candidate_names:
        if name in lower_map:
            return lower_map[name]

    return None


def _detect_region_column(df: pd.DataFrame) -> Optional[str]:
    """Try to find a column that looks like 'region'."""
    candidate_names = ["region", "area", "territory"]
    lower_map = {col.lower(): col for col in df.columns}
    for name in candidate_names:
        if name in lower_map:
            return lower_map[name]
    return None


def _detect_sales_rep_column(df: pd.DataFrame) -> Optional[str]:
    """Try to find a column that looks like 'sales representative'."""
    candidate_names = [
        "sales_rep",
        "sales representative",
        "salesperson",
        "rep",
        "account_manager",
    ]
    lower_map = {col.lower(): col for col in df.columns}
    for name in candidate_names:
        if name in lower_map:
            return lower_map[name]
    return None


def _build_result(answer: str, data: pd.DataFrame, chart_type: str = "bar") -> Dict:
    """
    Helper to build the standardized result structure for the rule-based path.
    """
    return {
        "answer": answer,
        "chart_type": chart_type,
        "data": data,
    }


def analyze_question(question: str, df: pd.DataFrame) -> Dict:
    """
    Rule-based analyzer.

    This function does NOT call OpenAI. It uses simple keyword
    matching and pandas operations (groupby, sum, idxmax) to handle
    a small set of supported questions.
    """
    q = question.lower()

    revenue_col = _detect_revenue_column(df)
    region_col = _detect_region_column(df)
    sales_rep_col = _detect_sales_rep_column(df)

    if revenue_col is None:
        return _build_result(
            answer=(
                "I could not find a revenue column in your dataset. "
                "Please make sure you have a column named something like "
                "'revenue', 'total_revenue', 'sales', or 'amount'."
            ),
            data=pd.DataFrame(),
            chart_type="bar",
        )

    # 1. Total revenue
    if "total revenue" in q or ("revenue" in q and "total" in q):
        total_revenue = df[revenue_col].sum()
        result_df = pd.DataFrame(
            {"metric": ["total_revenue"], "value": [total_revenue]}
        )
        answer = f"Total revenue is {total_revenue:.2f} based on column '{revenue_col}'."
        return _build_result(answer, result_df, chart_type="bar")

    # 2. Revenue by region
    if ("revenue" in q and "region" in q) or "revenue by region" in q:
        if region_col is None:
            return _build_result(
                answer=(
                    "I could not find a region column in your dataset. "
                    "Please make sure you have a column named something like "
                    "'region', 'area', or 'territory'."
                ),
                data=pd.DataFrame(),
                chart_type="bar",
            )

        grouped = (
            df.groupby(region_col)[revenue_col]
            .sum()
            .reset_index(name="total_revenue")
            .sort_values("total_revenue", ascending=False)
        )

        answer = "Here is revenue by region, sorted from highest to lowest."
        return _build_result(answer, grouped, chart_type="bar")

    # 3. Highest revenue region
    if ("highest" in q or "top" in q or "best" in q) and "region" in q:
        if region_col is None:
            return _build_result(
                answer=(
                    "I could not find a region column in your dataset to determine "
                    "the highest revenue region."
                ),
                data=pd.DataFrame(),
                chart_type="bar",
            )

        grouped = df.groupby(region_col)[revenue_col].sum()
        top_region = grouped.idxmax()
        top_revenue = grouped.max()

        result_df = grouped.reset_index(name="total_revenue").sort_values(
            "total_revenue", ascending=False
        )

        answer = (
            f"The highest revenue region is '{top_region}' "
            f"with total revenue of {top_revenue:.2f}."
        )
        return _build_result(answer, result_df, chart_type="bar")

    # 4. Revenue by product
    if ("revenue" in q and "product" in q) or "revenue by product" in q:
        product_col = None
        lower_map = {c.lower(): c for c in df.columns}
        for name in ["product", "item", "sku"]:
            if name in lower_map:
                product_col = lower_map[name]
                break

        if product_col is None:
            return _build_result(
                answer=(
                    "I could not find a product column in your dataset. "
                    "Please make sure you have a column named something like "
                    "'product', 'item', or 'sku'."
                ),
                data=pd.DataFrame(),
                chart_type="bar",
            )

        grouped = (
            df.groupby(product_col)[revenue_col]
            .sum()
            .reset_index(name="total_revenue")
            .sort_values("total_revenue", ascending=False)
        )

        answer = "Here is revenue by product, sorted from highest to lowest."
        return _build_result(answer, grouped, chart_type="bar")

    # 5. Top sales representative
    if ("top" in q or "best" in q or "highest" in q) and (
        "sales rep" in q or "sales representative" in q or "salesperson" in q or "rep" in q
    ):
        if sales_rep_col is None:
            return _build_result(
                answer=(
                    "I could not find a sales representative column in your dataset. "
                    "Please make sure you have a column named something like "
                    "'sales_rep', 'sales representative', 'salesperson', or 'rep'."
                ),
                data=pd.DataFrame(),
                chart_type="bar",
            )

        grouped = df.groupby(sales_rep_col)[revenue_col].sum()
        top_rep = grouped.idxmax()
        top_revenue = grouped.max()

        result_df = grouped.reset_index(name="total_revenue").sort_values(
            "total_revenue", ascending=False
        )

        answer = (
            f"The top sales representative is '{top_rep}' "
            f"with total revenue of {top_revenue:.2f}."
        )
        return _build_result(answer, result_df, chart_type="bar")

    # Fallback: unknown question
    return _build_result(
        answer=(
            "I did not understand this question based on my current rules. "
            "Supported questions include:\n"
            "1. total revenue\n"
            "2. revenue by region\n"
            "3. highest revenue region\n"
            "4. revenue by product\n"
            "5. top sales representative\n"
        ),
        data=pd.DataFrame(),
        chart_type="bar",
    )
