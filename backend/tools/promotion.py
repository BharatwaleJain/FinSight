from __future__ import annotations
from typing import Sequence
import numpy as np
import pandas as pd

def _currency(value) -> str:
    if pd.isna(value):
        return "NA"
    return f"₹{float(value):,.2f}"

def _plain(value) -> str:
    if pd.isna(value):
        return "NA"
    if float(value).is_integer():
        return f"{int(round(float(value))):d}"
    return f"{float(value):.2f}"

def rank_upgrade_candidates(
    segments: pd.DataFrame,
    from_persona: str,
    to_persona: str,
    feature_columns: Sequence[str],
    top_n: int = 10,
) -> pd.DataFrame:
    if segments.empty:
        return pd.DataFrame()
    if "Persona" not in segments.columns:
        raise ValueError("segments dataframe must include Persona column.")
    source = segments[segments["Persona"].astype(str).str.lower() == from_persona.lower()].copy()
    target = segments[segments["Persona"].astype(str).str.lower() == to_persona.lower()].copy()
    if source.empty or target.empty:
        return pd.DataFrame(
            [
                {
                    "message": f"Unable to compare '{from_persona}' to '{to_persona}' because one of the segments is missing.",
                    "from_persona": from_persona,
                    "to_persona": to_persona,
                }
            ]
        )
    feature_columns = [col for col in feature_columns if col in segments.columns]
    if not feature_columns:
        numeric = segments.select_dtypes(include="number").columns.tolist()
        feature_columns = [col for col in numeric if col not in {"Cluster", "SegmentRank"}][:5]
    target_means = target[feature_columns].mean(numeric_only=True)
    target_stds = target[feature_columns].std(numeric_only=True).replace(0, np.nan)
    source_means = source[feature_columns].mean(numeric_only=True)
    rows = []
    for _, row in source.iterrows():
        gaps = []
        signed_gap_score = 0.0
        for feature in feature_columns:
            current = row.get(feature)
            target_value = target_means.get(feature)
            std = target_stds.get(feature)
            if pd.isna(current) or pd.isna(target_value):
                continue
            delta = float(target_value - current)
            signed_gap_score += abs(delta) / (float(std) if pd.notna(std) and std != 0 else max(abs(float(target_value)), 1.0))
            if abs(delta) < 1e-9:
                continue
            if "balance" in feature.lower() or "spent" in feature.lower() or "transaction" in feature.lower():
                gap_text = f"{feature}: {'+' if delta > 0 else ''}{_currency(delta)}"
            else:
                gap_text = f"{feature}: {'+' if delta > 0 else ''}{_plain(delta)}"
            gaps.append(
                {
                    "feature": feature,
                    "current": current,
                    "target": target_value,
                    "delta": delta,
                    "text": gap_text,
                }
            )
        gaps.sort(key=lambda item: abs(item["delta"]), reverse=True)
        top_gaps = gaps[:3]
        gap_summary = ", ".join(item["text"] for item in top_gaps) if top_gaps else "Already at target centroid"
        rows.append(
            {
                "CustomerID": row.get("CustomerID"),
                "Persona": row.get("Persona"),
                "distance_to_target": round(float(signed_gap_score), 4),
                "gap_summary": gap_summary,
                "gaps": top_gaps,
                "source_profile": {feature: source_means.get(feature) for feature in feature_columns},
                "target_profile": {feature: target_means.get(feature) for feature in feature_columns},
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["distance_to_target", "CustomerID"], ascending=[True, True]).head(top_n).reset_index(drop=True)
    return out

def format_upgrade_recommendations(candidates: pd.DataFrame) -> list[str]:
    if candidates.empty:
        return []
    recommendations: list[str] = []
    for _, row in candidates.iterrows():
        cust = row.get("CustomerID")
        summary = row.get("gap_summary") or ""
        recommendations.append(f"Customer {cust}: {summary}")
    return recommendations