from __future__ import annotations
from typing import Sequence
import numpy as np
import pandas as pd

def _format_value(column: str, value) -> str:
    if pd.isna(value):
        return "NA"
    if "balance" in column.lower() or "spent" in column.lower() or "transaction" in column.lower():
        return f"₹{float(value):,.2f}"
    if "ratio" in column.lower() or "score" in column.lower():
        return f"{float(value):.2f}"
    if "age" in column.lower():
        return f"{float(value):.0f}"
    return f"{float(value):.2f}"

def explain_customer(
    customer: pd.Series | dict,
    cluster_mean: pd.Series | dict,
    cluster_std: pd.Series | dict,
    feature_columns: Sequence[str],
    top_n: int = 3,
):
    customer = pd.Series(customer)
    cluster_mean = pd.Series(cluster_mean)
    cluster_std = pd.Series(cluster_std).replace(0, np.nan)
    rows = []
    for feature in feature_columns:
        if feature not in customer.index or feature not in cluster_mean.index:
            continue
        value = customer[feature]
        mean = cluster_mean[feature]
        std = cluster_std.get(feature, np.nan)
        if pd.isna(std) or std == 0:
            z_score = 0.0
        else:
            z_score = float((value - mean) / std)
        rows.append(
            {
                "feature": feature,
                "value": value,
                "segment_average": mean,
                "z_score": z_score,
                "absolute_z": abs(z_score),
            }
        )
    rows.sort(key=lambda item: item["absolute_z"], reverse=True)
    top = rows[:top_n]
    if not top:
        return {
            "drivers": [],
            "explanation": "No Explainability Drivers Available",
            "z_distance": 0.0,
        }
    drivers = []
    explanation_bits = []
    for item in top:
        drivers.append(
            {
                "feature": item["feature"],
                "value": item["value"],
                "segment_average": item["segment_average"],
                "z_score": round(float(item["z_score"]), 3),
            }
        )
        direction = "above" if item["z_score"] > 0 else "below" if item["z_score"] < 0 else "at"
        explanation_bits.append(
            f"{item['feature']} is {direction} segment average ({_format_value(item['feature'], item['value'])} vs {_format_value(item['feature'], item['segment_average'])}, z={item['z_score']:+.2f})"
        )
    z_distance = float(np.sqrt(sum(item["z_score"] ** 2 for item in rows))) if rows else 0.0
    explanation = "; ".join(explanation_bits)
    return {
        "drivers": drivers,
        "explanation": explanation,
        "z_distance": round(z_distance, 3),
    }

def build_explainability_frame(
    segments: pd.DataFrame,
    feature_columns: Sequence[str],
    top_n: int = 3,
) -> pd.DataFrame:
    if segments.empty:
        return pd.DataFrame()
    cluster_means = segments.groupby("Cluster")[list(feature_columns)].mean(numeric_only=True)
    cluster_stds = segments.groupby("Cluster")[list(feature_columns)].std(numeric_only=True).fillna(0)
    rows = []
    for _, row in segments.iterrows():
        cluster = row["Cluster"]
        mean_row = cluster_means.loc[cluster]
        std_row = cluster_stds.loc[cluster]
        explanation = explain_customer(
            row,
            mean_row,
            std_row,
            feature_columns,
            top_n=top_n,
        )
        rows.append(
            {
                "CustomerID": row.get("CustomerID"),
                "Cluster": cluster,
                "Persona": row.get("Persona"),
                "z_distance": explanation["z_distance"],
                "drivers": explanation["drivers"],
                "explanation": explanation["explanation"],
            }
        )
    return pd.DataFrame(rows)