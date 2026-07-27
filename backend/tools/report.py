from __future__ import annotations
from datetime import datetime
import pandas as pd

class ReportGenerator:
    def generate(self, state):
        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "query": state.query,
            "intent": state.intent,
            "segment_summary": state.segment_summary,
            "segment_evaluation": state.segment_evaluation,
            "recommendations": state.recommendations,
            "query_result_preview": self._preview(state.query_result),
            "segment_explanations_preview": self._preview(state.segment_explanations),
            "conversion_opportunities_preview": self._preview(state.conversion_opportunities),
            "eda": state.eda_results,
            "summary": self._summary(state),
        }
        return report

    def _preview(self, value, max_rows: int = 10):
        if value is None:
            return None
        if isinstance(value, pd.DataFrame):
            return value.head(max_rows).to_dict(orient="records")
        if isinstance(value, pd.Series):
            return value.head(max_rows).to_dict()
        return value

    def _summary(self, state):
        summary = []
        if state.segment_summary:
            counts = state.segment_summary.get("counts") or {}
            if counts:
                summary.append(f"Generated {len(counts)} customer segment(s).")
        if state.recommendations:
            summary.append("Business recommendations were generated.")
        if state.eda_results:
            summary.append("EDA analysis completed.")
        if state.segment_explanations is not None and not state.segment_explanations.empty:
            summary.append("Customer-level explainability was computed.")
        if state.conversion_opportunities is not None and not state.conversion_opportunities.empty:
            summary.append("Upgrade candidates were ranked.")
        if not summary:
            summary.append("No analysis performed.")
        return " ".join(summary)