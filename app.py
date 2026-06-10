import streamlit as st
import pandas as pd
from agent.analyst_agent import build_agent
from agent.tools import set_dataframe
from utils.visualizer import generate_chart
from utils.cleaner import clean_dataframe

st.set_page_config(
    page_title="DataChat AI",
    page_icon="📊",
    layout="wide"
)

VISUAL_KEYWORDS = [
    "show", "plot", "chart", "graph", "visualize", "visualise",
    "trend", "compare", "distribution", "breakdown", "top",
    "over time", "monthly", "weekly", "yearly", "share",
    "proportion", "percentage", "spread", "correlation", "vs"
]

CLEAN_KEYWORDS = [
    "clean", "fix", "prepare", "improve data", "remove duplicates",
    "handle nulls", "missing values", "data quality", "accuracy"
]

SUGGESTIONS = [
    "What does this dataset contain?",
    "Clean and fix the data",
    "Show revenue by category",
    "What is the monthly trend?",
    "Show correlation between columns",
    "Give me a full data quality report",
]


def should_auto_chart(prompt: str) -> bool:
    return any(kw in prompt.lower() for kw in VISUAL_KEYWORDS)


def should_clean(prompt: str) -> bool:
    return any(kw in prompt.lower() for kw in CLEAN_KEYWORDS)


def reset_session():
    """Clear all data-related state when a new file is loaded."""
    for key in ["df", "agent", "messages", "cleaning_report",
                "data_cleaned", "pending_charts", "_quick_prompt"]:
        st.session_state.pop(key, None)


def render_cleaning_report(report: dict):
    st.markdown("### 🧹 Data Cleaning Report")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nulls fixed", f"{report['null_fix_rate']}%",
                f"-{report['original_nulls'] - report['cleaned_nulls']}")
    col2.metric("Duplicates removed",
                str(report['original_duplicates'] - report['cleaned_duplicates']))
    col3.metric("Accuracy before", f"{report['data_accuracy_before']}%")
    col4.metric("Accuracy after", f"{report['data_accuracy_after']}%",
                f"+{report['accuracy_improvement']}%")
    st.markdown("**Actions taken:**")
    for action in report["actions_taken"]:
        st.markdown(f"- {action}")
    before = report["original_shape"]
    after = report["cleaned_shape"]
    st.caption(
        f"Shape: {before[0]} rows × {before[1]} cols  →  "
        f"{after[0]} rows × {after[1]} cols  |  "
        f"{report['cells_affected']} cells modified"
    )


def process_prompt(prompt: str):
    """Run the agent on a prompt and render the response."""
    st.session_state["messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            st.session_state["pending_charts"] = []

            try:
                result = st.session_state["agent"].invoke({"input": prompt})
                response = result["output"]
            except Exception as e:
                response = f"Error: {str(e)}"

            st.markdown(response)

            # Render agent-generated charts
            charts_rendered = st.session_state.get("pending_charts", [])
            for c in charts_rendered:
                st.image(c["buf"], caption=c["title"], width="stretch")

            # Safety net fallback chart
            if not charts_rendered and should_auto_chart(prompt) \
                    and "df" in st.session_state:
                df = st.session_state["df"]
                numeric_cols = df.select_dtypes(include="number").columns.tolist()
                cat_cols = df.select_dtypes(include="object").columns.tolist()
                buf = None
                p = prompt.lower()

                if any(k in p for k in ["trend", "over time", "monthly"]):
                    if len(df.columns) >= 2 and numeric_cols:
                        buf = generate_chart(df, "line",
                                             df.columns[0], numeric_cols[0])
                elif any(k in p for k in ["distribution", "spread"]):
                    if numeric_cols:
                        buf = generate_chart(df, "histogram", numeric_cols[0], None)
                elif any(k in p for k in ["share", "proportion", "percent"]):
                    if cat_cols:
                        buf = generate_chart(df, "pie", cat_cols[0], None)
                elif "correlation" in p:
                    buf = generate_chart(df, "correlation", None, None)
                elif cat_cols and numeric_cols:
                    buf = generate_chart(df, "bar", cat_cols[0], numeric_cols[0])

                if buf:
                    st.caption("Auto-generated chart")
                    st.image(buf, width="stretch")
                    charts_rendered = [{"buf": buf, "title": "Auto chart"}]

            # Show cleaning report if this was a cleaning request
            cleaning_report = None
            if should_clean(prompt) and st.session_state.get("data_cleaned"):
                cleaning_report = st.session_state.get("cleaning_report")
                if cleaning_report:
                    render_cleaning_report(cleaning_report)
                    st.session_state["data_cleaned"] = False

            # Save to history
            msg_entry = {"role": "assistant", "content": response}
            if charts_rendered:
                msg_entry["charts"] = charts_rendered
            if cleaning_report:
                msg_entry["cleaning_report"] = cleaning_report
            st.session_state["messages"].append(msg_entry)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 DataChat AI")
    st.caption("Upload data. Ask anything.")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel", type=["csv", "xlsx"]
    )

    if uploaded_file:
        # FIX 1: Detect new file by fingerprint (name + size)
        file_fingerprint = f"{uploaded_file.name}_{uploaded_file.size}"

        if st.session_state.get("file_fingerprint") != file_fingerprint:
            # New file detected — reset everything cleanly
            reset_session()
            st.session_state["file_fingerprint"] = file_fingerprint

            try:
                if uploaded_file.name.endswith(".xlsx"):
                    df = pd.read_excel(uploaded_file)
                else:
                    df = pd.read_csv(uploaded_file)

                set_dataframe(df)
                st.session_state["df"] = df
                st.session_state["messages"] = []
                st.session_state["agent"] = build_agent()
                st.session_state["data_cleaned"] = False
                st.success(
                    f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns"
                )
            except Exception as e:
                st.error(f"Error loading file: {e}")
                st.session_state.pop("file_fingerprint", None)

        # Always show preview of current file
        if "df" in st.session_state:
            st.dataframe(st.session_state["df"].head(5), width="stretch")

    st.divider()

    # Manual cleaning panel
    if "df" in st.session_state:
        st.markdown("**🧹 Manual Data Cleaning**")
        with st.expander("Cleaning options"):
            remove_dups = st.checkbox("Remove duplicates", value=True)
            handle_nulls = st.checkbox("Handle missing values", value=True)
            null_strat = st.selectbox("Null strategy", ["smart", "drop_rows"])
            fix_types = st.checkbox("Fix data types", value=True)
            rem_outliers = st.checkbox("Remove outliers (z > 3)", value=False)
            fix_neg = st.checkbox("Fix negative values", value=True)
            std_case = st.checkbox("Standardize text casing", value=True)

        if st.button("Run Cleaning", use_container_width=True):
            with st.spinner("Cleaning data..."):
                options = {
                    "remove_duplicates": remove_dups,
                    "handle_nulls": handle_nulls,
                    "null_strategy": null_strat,
                    "fix_dtypes": fix_types,
                    "remove_outliers": rem_outliers,
                    "fix_negatives": fix_neg,
                    "standardize_casing": std_case,
                    "strip_whitespace": True,
                    "clean_column_names": True,
                }
                cleaned_df, report = clean_dataframe(
                    st.session_state["df"], options
                )
                st.session_state["df"] = cleaned_df
                set_dataframe(cleaned_df)
                st.session_state["cleaning_report"] = report
                st.session_state["data_cleaned"] = True
                st.session_state["agent"] = build_agent()
                st.success("Cleaning complete!")

    st.divider()

    # Manual chart panel
    if "df" in st.session_state:
        st.markdown("**📈 Manual Chart**")
        df = st.session_state["df"]
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        all_cols = df.columns.tolist()

        chart_type = st.selectbox(
            "Chart type",
            ["bar", "line", "histogram", "scatter",
             "pie", "box", "correlation", "area"]
        )
        x_col = st.selectbox("X axis", all_cols)
        y_col = (st.selectbox("Y axis", numeric_cols)
                 if chart_type in ["bar", "line", "scatter", "box", "area"]
                 else None)

        if st.button("Generate Chart", use_container_width=True):
            buf = generate_chart(df, chart_type, x_col, y_col)
            if buf:
                st.image(buf, width="stretch")
            else:
                st.warning("Could not generate chart. Check column types.")

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("💬 Chat with your Data")

if "df" not in st.session_state:
    st.info("Upload a CSV or Excel file from the sidebar to get started.")
    st.stop()

# Show cleaning report banner if available
if st.session_state.get("cleaning_report") and not st.session_state.get("data_cleaned"):
    render_cleaning_report(st.session_state["cleaning_report"])
    st.divider()

# Init messages
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Render existing chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("charts"):
            for c in msg["charts"]:
                st.image(c["buf"], caption=c["title"], width="stretch")
        if msg.get("cleaning_report"):
            render_cleaning_report(msg["cleaning_report"])

# FIX 2 & 3: Suggestions always visible, independent of chat history
# Rendered ABOVE the chat input, never disappear
with st.expander("💡 Suggested questions", expanded=len(st.session_state["messages"]) == 0):
    cols = st.columns(3)
    for i, s in enumerate(SUGGESTIONS):
        if cols[i % 3].button(s, key=f"sug_{s}", use_container_width=True):
            # FIX: Store in session state and let the normal prompt flow handle it
            # Do NOT call st.rerun() here — process directly
            st.session_state["_quick_prompt"] = s

# FIX: Chat input is ALWAYS rendered — never inside a conditional block
prompt = st.chat_input("Ask anything about your data...")

# Determine what to process this cycle
# Priority: typed input > suggestion click
active_prompt = None

if prompt:
    # User typed something — clear any pending suggestion
    st.session_state.pop("_quick_prompt", None)
    active_prompt = prompt
elif "_quick_prompt" in st.session_state:
    # Suggestion was clicked — use it and clear immediately
    active_prompt = st.session_state.pop("_quick_prompt")

# Process the active prompt
if active_prompt:
    process_prompt(active_prompt)