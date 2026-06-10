import pandas as pd
from langchain_core.tools import tool
from utils.visualizer import generate_chart
from utils.cleaner import clean_dataframe
import streamlit as st

_df: pd.DataFrame = None

def set_dataframe(df: pd.DataFrame):
    global _df
    _df = df

def get_current_df() -> pd.DataFrame:
    return _df


@tool
def get_dataframe_info(query: str) -> str:
    """Get basic info about the dataframe: shape, columns, dtypes, nulls,
    duplicates, and sample rows. Always call this first."""
    if _df is None:
        return "No dataframe loaded."
    return str({
        "shape": _df.shape,
        "columns": list(_df.columns),
        "dtypes": _df.dtypes.astype(str).to_dict(),
        "null_counts": _df.isnull().sum().to_dict(),
        "duplicate_rows": int(_df.duplicated().sum()),
        "sample": _df.head(3).to_markdown(),
    })


@tool
def run_pandas_query(code: str) -> str:
    """Run a pandas operation on the dataframe.
    Always use 'df' as the variable name.
    Example: df.groupby('category')['revenue'].sum().to_string()
    Always return a string result."""
    if _df is None:
        return "No dataframe loaded."
    try:
        result = eval(code, {"__builtins__": {}},
                      {"df": _df, "pd": pd})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def get_statistics(column_name: str) -> str:
    """Get detailed statistics for a specific column —
    numeric stats or value counts for categorical."""
    if _df is None:
        return "No dataframe loaded."
    if column_name not in _df.columns:
        return (f"Column '{column_name}' not found. "
                f"Available: {list(_df.columns)}")
    col = _df[column_name]
    if pd.api.types.is_numeric_dtype(col):
        return col.describe().to_string()
    return f"Value counts:\n{col.value_counts().head(10).to_string()}"


@tool
def auto_generate_chart(chart_type: str, x_col: str,
                         y_col: str, title: str) -> str:
    """
    Generate and display a chart. Pick the right chart_type:

    - "bar"         → compare categories vs a numeric value
    - "line"        → show trends over time or a sequence
    - "histogram"   → distribution of a single numeric column
    - "scatter"     → relationship between two numeric columns
    - "pie"         → proportion/share of a categorical column
    - "box"         → spread/outliers of numeric grouped by category
    - "correlation" → correlation heatmap between all numeric columns
    - "area"        → cumulative trend over time

    Keyword triggers:
    - "top / compare / by category"   → bar
    - "trend / over time / monthly"   → line or area
    - "distribution / spread"         → histogram
    - "relationship / correlation"    → scatter or correlation
    - "share / proportion / percent"  → pie
    - "outlier / range / variance"    → box

    Pass "none" for x_col or y_col when not needed.
    ALWAYS generate a chart for visual questions.
    """
    if _df is None:
        return "No dataframe loaded."

    x = None if x_col.lower() == "none" else x_col
    y = None if y_col.lower() == "none" else y_col

    if x and x not in _df.columns:
        return f"Column '{x}' not found. Available: {list(_df.columns)}"
    if y and y not in _df.columns:
        return f"Column '{y}' not found. Available: {list(_df.columns)}"

    buf = generate_chart(_df, chart_type, x, y, title)
    if buf is None:
        return (f"Could not generate {chart_type} chart. "
                f"Check that column types are correct for this chart.")

    if "pending_charts" not in st.session_state:
        st.session_state["pending_charts"] = []
    st.session_state["pending_charts"].append({
        "buf": buf, "title": title or f"{chart_type} chart"
    })
    return (f"Chart generated: {title or chart_type} "
            f"(x={x_col}, y={y_col})")


@tool
def clean_data(
    remove_duplicates: bool = True,
    handle_nulls: bool = True,
    null_strategy: str = "smart",
    fix_dtypes: bool = True,
    remove_outliers: bool = False,
    fix_negatives: bool = True,
    standardize_casing: bool = True,
    strip_whitespace: bool = True,
    clean_column_names: bool = True,
) -> str:
    """
    Clean the dataframe and return a detailed report with accuracy scores.

    Parameters:
    - remove_duplicates: Remove duplicate rows
    - handle_nulls: Fill or drop missing values
    - null_strategy: "smart" (median/mode fill) or "drop_rows"
    - fix_dtypes: Auto-convert columns to correct types
    - remove_outliers: Remove rows with z-score > 3 in numeric columns
    - fix_negatives: Fix negative values in price/revenue/quantity columns
    - standardize_casing: Standardize text to Title Case in categoricals
    - strip_whitespace: Strip whitespace from text columns
    - clean_column_names: Convert column names to snake_case

    Always call this when user asks to "clean", "fix", "prepare",
    or "improve" the data. Report accuracy before and after.
    """
    global _df
    if _df is None:
        return "No dataframe loaded."

    options = {
        "remove_duplicates": remove_duplicates,
        "handle_nulls": handle_nulls,
        "null_strategy": null_strategy,
        "fix_dtypes": fix_dtypes,
        "remove_outliers": remove_outliers,
        "fix_negatives": fix_negatives,
        "standardize_casing": standardize_casing,
        "strip_whitespace": strip_whitespace,
        "clean_column_names": clean_column_names,
    }

    cleaned_df, report = clean_dataframe(_df, options)

    # Update the global df with the cleaned version
    _df = cleaned_df
    if "df" in st.session_state:
        st.session_state["df"] = cleaned_df
    st.session_state["cleaning_report"] = report
    st.session_state["data_cleaned"] = True

    summary = f"""
DATA CLEANING COMPLETE
======================
Shape: {report['original_shape']} → {report['cleaned_shape']}
Rows removed: {report['rows_removed']}
Cells affected: {report['cells_affected']}

NULL VALUES
-----------
Before: {report['original_nulls']} nulls
After:  {report['cleaned_nulls']} nulls
Fixed:  {report['null_fix_rate']}%

DUPLICATES
----------
Before: {report['original_duplicates']}
After:  {report['cleaned_duplicates']}
Fixed:  {report['dup_fix_rate']}%

DATA ACCURACY SCORE
-------------------
Before: {report['data_accuracy_before']}%
After:  {report['data_accuracy_after']}%
Improvement: +{report['accuracy_improvement']}%

ACTIONS TAKEN ({len(report['actions_taken'])})
{chr(10).join(f"  • {a}" for a in report['actions_taken'])}
"""
    return summary