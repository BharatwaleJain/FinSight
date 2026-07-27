from __future__ import annotations
import pandas as pd

def dataset_summary(df: pd.DataFrame):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024**2), 2),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }

def missing_values(df: pd.DataFrame):
    missing = df.isna().sum()
    missing = missing[missing > 0]
    return missing.sort_values(ascending=False).to_dict()

def numerical_statistics(df: pd.DataFrame):
    numeric = df.select_dtypes(include="number")
    if len(numeric) > 1000:
        numeric = numeric.head(1000)
    return numeric.describe().round(2).to_dict()

def categorical_statistics(df: pd.DataFrame):
    categorical = df.select_dtypes(
        include=["object", "category"]
    )
    stats = {}
    for col in categorical.columns:
        stats[col] = (
            categorical[col]
            .value_counts()
            .head(10)
            .to_dict()
        )
    return stats

def correlation_matrix(df: pd.DataFrame):
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(numeric_only=True)

def detect_outliers(df: pd.DataFrame):
    numeric = df.select_dtypes(include="number")
    result = {}
    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = numeric[
            (numeric[col] < lower)
            | (numeric[col] > upper)
        ]
        result[col] = len(outliers)
    return result

def eda_summary(df: pd.DataFrame):
    return {
        "summary": dataset_summary(df),
        "missing": missing_values(df),
        "numerical": numerical_statistics(df),
        "categorical": categorical_statistics(df),
        "outliers": detect_outliers(df),
    }