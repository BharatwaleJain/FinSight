from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd

def print_header(title: str):
    print("=" * 50)
    print(title)
    print("=" * 50)

def percentage(series):
    return (series / series.sum()) * 100

def save_dataframe(df: pd.DataFrame, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return str(path)

def safe_to_string(value: Any, max_rows: int = 10) -> str:
    if value is None:
        return ""
    if isinstance(value, pd.DataFrame):
        if value.empty:
            return "No Rows"
        return value.head(max_rows).to_string(index=False)
    if isinstance(value, pd.Series):
        return value.head(max_rows).to_string()
    if isinstance(value, dict):
        parts = []
        for key, val in list(value.items())[:max_rows]:
            parts.append(f"{key}: {safe_to_string(val, max_rows=max_rows)}")
        return "\n".join(parts)
    return str(value)