from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import pandas as pd

from backend.tools.preprocessing import DataQualityReport

@dataclass
class FinSightState:
    query: str = ""
    intent: str = ""
    target_persona: str = ""
    filters: dict = field(default_factory=dict)
    plan: list[str] = field(default_factory=list)
    requires_user_input: bool = False
    question: Optional[str] = None
    response: Any = None
    bank_df: Optional[pd.DataFrame] = None
    credit_df: Optional[pd.DataFrame] = None
    transaction_features: Optional[pd.DataFrame] = None
    credit_features: Optional[pd.DataFrame] = None
    segment_model: Any = None
    segment_scaler: Any = None
    segment_basis_features: list[str] = field(default_factory=list)
    requested_segment_count: Optional[int] = None
    segment_names: list[str] = field(default_factory=list)
    segments: Optional[pd.DataFrame] = None
    segment_evaluation: dict = field(default_factory=dict)
    segment_explanations: Optional[pd.DataFrame] = None
    conversion_from_persona: Optional[str] = None
    conversion_to_persona: Optional[str] = None
    conversion_opportunities: Optional[pd.DataFrame] = None
    segments_csv_path: Optional[str] = None
    persona_mapping: dict = field(default_factory=dict)
    segment_summary: dict = field(default_factory=dict)
    quality_reports: dict[str, DataQualityReport] = field(default_factory=dict)
    eda_results: dict = field(default_factory=dict)
    plots: dict = field(default_factory=dict)
    query_result: Any = None
    recommendations: Any = None
    report: Optional[dict] = None