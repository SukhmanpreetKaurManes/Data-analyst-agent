import pandas as pd
import numpy as np
from scipy import stats


def generate_cleaning_report(original_df: pd.DataFrame,
                              cleaned_df: pd.DataFrame,
                              actions: list[str]) -> dict:
    total_original = original_df.shape[0] * original_df.shape[1]
    original_nulls = original_df.isnull().sum().sum()
    cleaned_nulls = cleaned_df.isnull().sum().sum()

    original_dups = original_df.duplicated().sum()
    cleaned_dups = cleaned_df.duplicated().sum()

    null_fix_rate = (
        ((original_nulls - cleaned_nulls) / original_nulls * 100)
        if original_nulls > 0 else 100.0
    )
    dup_fix_rate = (
        ((original_dups - cleaned_dups) / original_dups * 100)
        if original_dups > 0 else 100.0
    )

    cells_affected = 0
    for col in original_df.columns:
        if col in cleaned_df.columns:
            try:
                changed = (original_df[col].astype(str) !=
                           cleaned_df[col].astype(str)).sum()
                cells_affected += changed
            except Exception:
                pass

    data_accuracy = round(
        max(0, 100 - (original_nulls / max(total_original, 1)) * 100 -
            (original_dups / max(original_df.shape[0], 1)) * 10), 2
    )
    cleaned_accuracy = round(
        max(0, 100 - (cleaned_nulls / max(total_original, 1)) * 100 -
            (cleaned_dups / max(cleaned_df.shape[0], 1)) * 10), 2
    )

    return {
        "original_shape": original_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "original_nulls": int(original_nulls),
        "cleaned_nulls": int(cleaned_nulls),
        "null_fix_rate": round(null_fix_rate, 1),
        "original_duplicates": int(original_dups),
        "cleaned_duplicates": int(cleaned_dups),
        "dup_fix_rate": round(dup_fix_rate, 1),
        "cells_affected": int(cells_affected),
        "rows_removed": original_df.shape[0] - cleaned_df.shape[0],
        "data_accuracy_before": data_accuracy,
        "data_accuracy_after": cleaned_accuracy,
        "accuracy_improvement": round(cleaned_accuracy - data_accuracy, 2),
        "actions_taken": actions,
    }


def clean_dataframe(df: pd.DataFrame, options: dict) -> tuple[pd.DataFrame, dict]:
    cleaned = df.copy()
    actions = []

    # 1. Strip whitespace from string columns
    if options.get("strip_whitespace", True):
        for col in cleaned.select_dtypes(include="object").columns:
            cleaned[col] = cleaned[col].str.strip()
        actions.append("Stripped leading/trailing whitespace from text columns")

    # 2. Standardize column names
    if options.get("clean_column_names", True):
        original_cols = cleaned.columns.tolist()
        cleaned.columns = (
            cleaned.columns.str.strip()
            .str.lower()
            .str.replace(r"[^\w]", "_", regex=True)
            .str.replace(r"_+", "_", regex=True)
            .str.strip("_")
        )
        if cleaned.columns.tolist() != original_cols:
            actions.append("Standardized column names to snake_case")

    # 3. Remove duplicate rows
    if options.get("remove_duplicates", True):
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        removed = before - len(cleaned)
        if removed > 0:
            actions.append(f"Removed {removed} duplicate rows")

    # 4. Fix data types — parse dates and numbers
    if options.get("fix_dtypes", True):
        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                # Try numeric
                try:
                    numeric = pd.to_numeric(
                        cleaned[col].str.replace(",", ""), errors="raise"
                    )
                    cleaned[col] = numeric
                    actions.append(f"Converted '{col}' to numeric")
                    continue
                except Exception:
                    pass
                # Try datetime
                if any(kw in col.lower()
                       for kw in ["date", "time", "dt", "created", "updated"]):
                    try:
                        cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
                        actions.append(f"Converted '{col}' to datetime")
                    except Exception:
                        pass

    # 5. Handle missing values
    if options.get("handle_nulls", True):
        strategy = options.get("null_strategy", "smart")
        for col in cleaned.columns:
            null_count = cleaned[col].isnull().sum()
            if null_count == 0:
                continue
            null_pct = null_count / len(cleaned) * 100

            if null_pct > 60:
                cleaned = cleaned.drop(columns=[col])
                actions.append(
                    f"Dropped column '{col}' ({null_pct:.0f}% missing)"
                )
                continue

            if strategy == "smart":
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    fill_val = cleaned[col].median()
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    actions.append(
                        f"Filled {null_count} nulls in '{col}' with median "
                        f"({fill_val:.2f})"
                    )
                else:
                    fill_val = cleaned[col].mode()[0] if len(
                        cleaned[col].mode()) > 0 else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    actions.append(
                        f"Filled {null_count} nulls in '{col}' with mode "
                        f"('{fill_val}')"
                    )
            elif strategy == "drop_rows":
                before = len(cleaned)
                cleaned = cleaned.dropna()
                actions.append(
                    f"Dropped {before - len(cleaned)} rows with null values"
                )
                break

    # 6. Remove outliers
    if options.get("remove_outliers", False):
        numeric_cols = cleaned.select_dtypes(include="number").columns
        for col in numeric_cols:
            z = np.abs(stats.zscore(cleaned[col].dropna()))
            outliers = (z > 3).sum()
            if outliers > 0:
                cleaned = cleaned[
                    (np.abs(stats.zscore(
                        cleaned[col].fillna(cleaned[col].median())
                    )) <= 3)
                ]
                actions.append(
                    f"Removed {outliers} outliers from '{col}' (z-score > 3)"
                )

    # 7. Fix negative values in columns that shouldn't have them
    if options.get("fix_negatives", False):
        for col in cleaned.select_dtypes(include="number").columns:
            if any(kw in col.lower()
                   for kw in ["price", "quantity", "qty", "revenue",
                               "sales", "amount", "cost", "profit"]):
                neg_count = (cleaned[col] < 0).sum()
                if neg_count > 0:
                    cleaned[col] = cleaned[col].abs()
                    actions.append(
                        f"Fixed {neg_count} negative values in '{col}'"
                    )

    # 8. Standardize text casing in categorical columns
    if options.get("standardize_casing", True):
        for col in cleaned.select_dtypes(include="object").columns:
            if cleaned[col].nunique() < 50:
                cleaned[col] = cleaned[col].str.title()
                actions.append(f"Standardized casing in '{col}'")

    if not actions:
        actions.append("Data is already clean — no issues found")

    report = generate_cleaning_report(df, cleaned, actions)
    return cleaned, report