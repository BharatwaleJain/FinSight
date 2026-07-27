from __future__ import annotations
import re
from typing import Iterable, Sequence
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from backend.config import RANDOM_STATE

DEFAULT_FEATURE_COLUMNS = [
    "AvgBalance",
    "AvgTransaction",
    "TransactionCount",
    "TotalSpent",
    "TransactionsPerDay",
    "WeekendRatio",
    "Age",
]

DEFAULT_PERSONA_NAME_SETS = {
    2: ["Priority Customers", "Regular Customers"],
    3: ["Priority Customers", "Regular Customers", "Dormant Customers"],
    4: [
        "Priority Customers",
        "High Value Customers",
        "Regular Customers",
        "Dormant Customers",
    ],
    5: [
        "Priority Customers",
        "High Value Customers",
        "Regular Customers",
        "At Risk Customers",
        "Dormant Customers",
    ],
    6: [
        "Priority Customers",
        "High Value Customers",
        "Regular Customers",
        "Growing Customers",
        "At Risk Customers",
        "Dormant Customers",
    ],
}

FEATURE_SYNONYMS = {
    "balance": ["AvgBalance"],
    "total balance": ["AvgBalance"],
    "account balance": ["AvgBalance"],
    "avg balance": ["AvgBalance"],
    "average balance": ["AvgBalance"],
    "transaction": ["AvgTransaction", "TransactionCount"],
    "transactions": ["TransactionCount", "TransactionsPerDay"],
    "transaction frequency": ["TransactionCount", "TransactionsPerDay"],
    "frequency": ["TransactionCount", "TransactionsPerDay"],
    "spend": ["TotalSpent", "AvgTransaction"],
    "spending": ["TotalSpent", "AvgTransaction"],
    "value": ["AvgBalance", "TotalSpent", "AvgTransaction"],
    "activity": ["TransactionsPerDay", "WeekendRatio"],
    "engagement": ["TransactionsPerDay", "WeekendRatio"],
    "digital": ["TransactionsPerDay"],
    "weekend": ["WeekendRatio"],
    "age": ["Age"],
    "velocity": ["TransactionsPerDay", "TransactionCount"],
}

KNOWN_PERSONA_LABELS = [
    ("priority customers", "Priority Customers"),
    ("priority", "Priority Customers"),
    ("premium customers", "Priority Customers"),
    ("premium", "Priority Customers"),
    ("high value customers", "High Value Customers"),
    ("high value", "High Value Customers"),
    ("regular customers", "Regular Customers"),
    ("regular", "Regular Customers"),
    ("dormant customers", "Dormant Customers"),
    ("dormant", "Dormant Customers"),
    ("at risk customers", "At Risk Customers"),
    ("at risk", "At Risk Customers"),
    ("emerging customers", "Emerging Customers"),
    ("emerging", "Emerging Customers"),
    ("frequent users", "Frequent Users"),
    ("frequent", "Frequent Users"),
    ("new customers", "New Customers"),
    ("new", "New Customers"),
]

def _dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result

def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())

def infer_requested_features(
    query: str | None,
    available_columns: Sequence[str] | None = None,
) -> list[str]:
    available = list(available_columns or DEFAULT_FEATURE_COLUMNS)
    q = _normalize_whitespace(query or "")
    requested: list[str] = []
    for phrase, cols in FEATURE_SYNONYMS.items():
        if phrase in q:
            requested.extend(cols)
    for col in available:
        if col.lower() in q:
            requested.append(col)
    if "credit" in q:
        requested.extend(["AvgBalance", "TransactionCount"])
    requested = [c for c in requested if c in available]
    requested = _dedupe_keep_order(requested)
    return requested

def infer_segment_names(query: str | None) -> list[str]:
    q = _normalize_whitespace(query or "")
    matches: list[tuple[int, str]] = []
    for phrase, canonical in KNOWN_PERSONA_LABELS:
        start = q.find(phrase)
        if start != -1:
            matches.append((start, canonical))
    matches.sort(key=lambda item: item[0])
    ordered = [label for _, label in matches]
    return _dedupe_keep_order(ordered)

def infer_requested_segment_count(query: str | None) -> int | None:
    q = _normalize_whitespace(query or "")
    match = re.search(r"\b(\d{1,2})\s+(?:segments?|clusters?|groups?)\b", q)
    if match:
        value = int(match.group(1))
        return value if value >= 2 else None
    return None

def select_feature_columns(
    df: pd.DataFrame,
    requested_features: Sequence[str] | None = None,
) -> list[str]:
    requested = list(requested_features or [])
    available_numeric = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]
    if not requested:
        requested = [col for col in DEFAULT_FEATURE_COLUMNS if col in available_numeric]
    cleaned = [col for col in requested if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
    cleaned = _dedupe_keep_order(cleaned)
    if not cleaned:
        cleaned = [col for col in DEFAULT_FEATURE_COLUMNS if col in available_numeric]
    if not cleaned:
        cleaned = available_numeric[: min(5, len(available_numeric))]
    if not cleaned:
        raise ValueError("No numeric features available for clustering.")
    return cleaned

def evaluate_segmentation(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    requested_k: int | None = None,
    k_min: int = 2,
    k_max: int = 6,
) -> dict:
    features = select_feature_columns(df, feature_columns)
    feature_frame = df[features].fillna(0).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_frame)
    n_samples = len(feature_frame)
    max_possible = max(2, min(k_max, n_samples - 1 if n_samples > 2 else 2))
    min_possible = min(k_min, max_possible)
    evaluations: dict[int, dict] = {}
    best_k = None
    best_score = -1.0
    for k in range(min_possible, max_possible + 1):
        if k >= n_samples:
            continue
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        labels = model.fit_predict(X)
        if len(set(labels)) < 2:
            score = float("nan")
        else:
            score = float(
                silhouette_score(
                    X,
                    labels,
                    sample_size=min(100, len(X)),
                    random_state=RANDOM_STATE,
                )
            )
        evaluations[k] = {
            "k": k,
            "silhouette_score": None if np.isnan(score) else round(score, 6),
            "inertia": float(model.inertia_),
        }
        if not np.isnan(score) and score > best_score:
            best_score = score
            best_k = k
    if requested_k is not None:
        chosen_k = int(max(2, min(int(requested_k), max_possible, n_samples - 1 if n_samples > 2 else 2)))
    else:
        chosen_k = best_k or min(4, max_possible)
    if chosen_k >= n_samples:
        chosen_k = max(2, n_samples - 1)
    chosen_model = KMeans(
        n_clusters=chosen_k,
        random_state=RANDOM_STATE,
        n_init="auto",
    )
    chosen_labels = chosen_model.fit_predict(X)
    chosen_score = None
    if len(set(chosen_labels)) > 1:
        chosen_score = round(
            float(
                silhouette_score(
                    X,
                    chosen_labels,
                    sample_size=min(100, len(X)),
                    random_state=RANDOM_STATE,
                )
            ),
            6,
        )
    return {
        "feature_columns": list(features),
        "evaluations": evaluations,
        "chosen_k": int(chosen_k),
        "chosen_silhouette_score": chosen_score,
        "scaler": scaler,
        "scaled_matrix": X,
        "model": chosen_model,
    }

def segment_transaction_customers(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    n_clusters: int | None = None,
):
    features = select_feature_columns(df, feature_columns)
    feature_frame = df[features].fillna(0).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_frame)
    if n_clusters is None:
        n_clusters = 4
    n_clusters = int(max(2, min(int(n_clusters), len(feature_frame) - 1 if len(feature_frame) > 2 else 2)))
    model = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init="auto",
    )
    clusters = model.fit_predict(X)
    result = df.copy()
    result["Cluster"] = clusters
    result.attrs["feature_columns"] = list(features)
    result.attrs["scaler"] = scaler
    result.attrs["kmeans_model"] = model
    return result, model

def _cluster_scores(df: pd.DataFrame, basis_features: Sequence[str]) -> pd.Series:
    basis = [col for col in basis_features if col in df.columns]
    if not basis:
        basis = [col for col in DEFAULT_FEATURE_COLUMNS if col in df.columns][:4]
    cluster_means = df.groupby("Cluster")[basis].mean(numeric_only=True)
    if cluster_means.empty:
        return pd.Series(dtype=float)
    standardized = cluster_means.copy()
    for col in standardized.columns:
        col_std = standardized[col].std(ddof=0)
        if pd.isna(col_std) or col_std == 0:
            standardized[col] = 0.0
        else:
            standardized[col] = (standardized[col] - standardized[col].mean()) / col_std
    return standardized.mean(axis=1)

def assign_personas(
    df: pd.DataFrame,
    segment_names: Sequence[str] | None = None,
    basis_features: Sequence[str] | None = None,
):
    if "Cluster" not in df.columns:
        raise ValueError("assign_personas expects a dataframe with a Cluster column.")
    score_series = _cluster_scores(df, basis_features or [])
    ordered_clusters = list(score_series.sort_values(ascending=False).index)
    n_clusters = int(df["Cluster"].nunique())
    if segment_names:
        names = list(segment_names)
    else:
        names = list(DEFAULT_PERSONA_NAME_SETS.get(n_clusters, []))
        if not names:
            names = [f"Segment {i + 1}" for i in range(n_clusters)]
    if len(names) < n_clusters:
        extras = [f"Segment {i + 1}" for i in range(len(names), n_clusters)]
        names = names + extras
    if len(names) > n_clusters:
        names = names[:n_clusters]
    personas = {}
    for rank, cluster in enumerate(ordered_clusters):
        personas[int(cluster)] = names[rank]
    remaining_clusters = [int(c) for c in sorted(df["Cluster"].unique()) if int(c) not in personas]
    for i, cluster in enumerate(remaining_clusters, start=len(personas)):
        personas[cluster] = names[min(i, len(names) - 1)]
    out = df.copy()
    out["Persona"] = out["Cluster"].map(personas)
    out["SegmentRank"] = out["Cluster"].map({cluster: rank + 1 for rank, cluster in enumerate(ordered_clusters)})
    return out, personas

def summarize_personas(df: pd.DataFrame) -> dict:
    if "Persona" not in df.columns:
        return {}
    summary = (
        df.groupby("Persona")
        .agg(
            Customers=("Persona", "count"),
            AvgBalance=("AvgBalance", "mean"),
            AvgTransaction=("AvgTransaction", "mean"),
            TransactionCount=("TransactionCount", "mean"),
            TotalSpent=("TotalSpent", "mean"),
            TransactionsPerDay=("TransactionsPerDay", "mean"),
        )
        .round(2)
    )
    return summary.reset_index().to_dict(orient="records")