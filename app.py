import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_query_engine import AIQueryEngine, AnalysisResult


@dataclass
class SessionStateKeys:
    DATAFRAME: str = "uploaded_df"
    ENGINE: str = "ai_engine"


def get_engine() -> Optional[AIQueryEngine]:
    if SessionStateKeys.ENGINE not in st.session_state:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.warning(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it before asking questions so the AI can interpret your queries."
            )
            return None

        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        st.session_state[SessionStateKeys.ENGINE] = AIQueryEngine(api_key=api_key, model=model)
    return st.session_state[SessionStateKeys.ENGINE]


def load_dataframe(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    # Try to parse date-like columns
    for col in df.columns:
        if "date" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
            except (ValueError, TypeError):
                pass
    return df


def render_sidebar():
    st.sidebar.title("Talking Rabbitt – Controls")
    st.sidebar.markdown(
        "1. Upload a CSV file\n"
        "2. Preview your data\n"
        "3. Ask a question in natural language\n"
        "4. Explore the generated charts"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**OpenAI Settings**")
    default_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    st.sidebar.text_input("Model name", value=default_model, key="model_name_sidebar")


def main():
    st.set_page_config(
        page_title="Talking Rabbitt – AI Analytics Prototype",
        layout="wide",
    )

    render_sidebar()

    st.title("🐇 Talking Rabbitt – Conversational Analytics")
    st.caption(
        "Upload a CSV dataset and ask natural language questions. "
        "Talking Rabbitt uses OpenAI + pandas to turn your questions into analytics."
    )

    with st.expander("About this prototype", expanded=False):
        st.markdown(
            "- **Goal**: Let you chat with your tabular data using natural language.\n"
            "- **How it works**: OpenAI interprets the question and suggests an analysis plan. "
            "Pandas executes the plan and Plotly renders charts.\n"
            "- **Note**: This is a prototype; always review results before making important decisions."
        )

    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = load_dataframe(uploaded_file)
        st.session_state[SessionStateKeys.DATAFRAME] = df

    df: Optional[pd.DataFrame] = st.session_state.get(SessionStateKeys.DATAFRAME)

    if df is None:
        st.info("Upload a CSV file to get started. A small `sample_sales.csv` is included in this project.")
        return

    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Dataset info"):
        st.write("**Shape**:", df.shape)
        st.write("**Columns**:")
        st.dataframe(
            pd.DataFrame(
                {
                    "column": df.columns,
                    "dtype": [str(t) for t in df.dtypes],
                    "non-null count": df.notna().sum().values,
                }
            ),
            use_container_width=True,
        )

    st.markdown("### Ask a question about your data")
    question = st.text_area(
        "Example questions: "
        "`What is total revenue by region?`, "
        "`Show monthly sales trend`, "
        "`Which product has the highest profit?`",
        height=80,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        ask_clicked = st.button("Ask Talking Rabbitt", type="primary")
    with col2:
        show_plan = st.checkbox("Show AI analysis plan (debug)", value=False)

    if ask_clicked and question.strip():
        engine = get_engine()
        if engine is None:
            st.stop()

        # Allow user to override model from sidebar
        model_from_sidebar = st.session_state.get("model_name_sidebar")
        if model_from_sidebar and model_from_sidebar != engine.model:
            engine.model = model_from_sidebar

        with st.spinner("Thinking with your data..."):
            try:
                result: AnalysisResult = engine.answer_question(df, question)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Something went wrong while answering your question: {exc}")
                return

        st.markdown("### Answer")
        st.markdown(result.answer_markdown)

        # Show a short, AI-generated insight derived from the analysis result
        if getattr(result, "insight", None):
            st.success(f"Insight: {result.insight}")

        if result.figure is not None:
            st.markdown("### Visualization")
            st.plotly_chart(result.figure, use_container_width=True)

        # Helpful guide for follow-up exploration
        st.markdown("### Suggested questions")
        st.info(
            "- **Which region has highest revenue?**\n"
            "- **What is the total revenue?**\n"
            "- **Which product sells the most?**\n"
            "- **Who is the top sales representative?**"
        )

        if show_plan and result.debug_plan is not None:
            st.markdown("### AI Analysis Plan (debug)")
            st.json(result.debug_plan)


if __name__ == "__main__":
    main()

