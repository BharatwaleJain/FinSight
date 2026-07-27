from __future__ import annotations
import json
import re
from typing import Any
from google import genai
from google.genai import types

from backend.config import GEMINI_MODEL, GOOGLE_API_KEY
from backend.tools.segmentation import *

class GeminiPlanner:
    def __init__(self):
        self.client = None
        self.client = genai.Client(api_key=GOOGLE_API_KEY)

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip().lower())

    def _infer_intent(self, query: str) -> str:
        q = self._normalize(query)
        if any(term in q for term in ["report", "dashboard", "summary report", "complete report"]):
            return "report"
        if any(term in q for term in ["recommend", "offer", "upsell", "cross-sell", "convert", "upgrade", "retention"]):
            return "recommendation"
        if any(term in q for term in ["segment", "cluster", "persona", "segmentation"]):
            return "segmentation"
        if any(term in q for term in ["average", "avg", "count", "sum", "top", "compare", "what is", "how many"]):
            return "data_query"
        return "query"

    def _infer_filters(self, query: str) -> dict[str, Any]:
        q = self._normalize(query)
        filters = {
            "gender": None,
            "location": None,
            "min_transaction": None,
            "max_transaction": None,
        }
        if "female" in q or "women" in q:
            filters["gender"] = "F"
        elif "male" in q:
            filters["gender"] = "M"
        location_match = re.search(r"(?:in|from|at)\s+([a-z][a-z\s]+)", q)
        if location_match:
            location = location_match.group(1).strip()
            if len(location.split()) <= 3:
                filters["location"] = location.title()
        min_match = re.search(r"(?:above|over|greater than|more than|at least)\s+₹?([\d,.]+)", q)
        if min_match:
            filters["min_transaction"] = float(min_match.group(1).replace(",", ""))
        max_match = re.search(r"(?:below|under|less than|up to|at most)\s+₹?([\d,.]+)", q)
        if max_match:
            filters["max_transaction"] = float(max_match.group(1).replace(",", ""))
        return filters

    def _infer_persona(self, query: str) -> str:
        q = self._normalize(query)
        for phrase, persona in [
            ("priority", "Priority Customers"),
            ("premium", "Priority Customers"),
            ("high value", "High Value Customers"),
            ("regular", "Regular Customers"),
            ("dormant", "Dormant Customers"),
            ("at risk", "At Risk Customers"),
            ("frequent", "Frequent Users"),
        ]:
            if phrase in q:
                return persona
        return ""

    def _infer_conversion(self, query: str) -> tuple[str | None, str | None]:
        q = self._normalize(query)
        if not any(term in q for term in ["convert", "upgrade", "move", "promotion", "retain", "upsell"]):
            return None, None
        from_persona = None
        to_persona = None
        if "regular" in q:
            from_persona = "Regular Customers"
        elif "dormant" in q:
            from_persona = "Dormant Customers"
        elif "at risk" in q:
            from_persona = "At Risk Customers"
        if "priority" in q or "premium" in q:
            to_persona = "Priority Customers"
        elif "high value" in q:
            to_persona = "High Value Customers"
        return from_persona, to_persona

    def _heuristic_plan(self, query: str) -> dict[str, Any]:
        intent = self._infer_intent(query)
        segment_basis_features = infer_requested_features(query)
        segment_names = infer_segment_names(query)
        requested_segment_count = infer_requested_segment_count(query)
        filters = self._infer_filters(query)
        target_persona = self._infer_persona(query)
        conversion_from_persona, conversion_to_persona = self._infer_conversion(query)
        plan = {
            "intent": intent,
            "plan": [],
            "target_persona": target_persona or None,
            "filters": filters,
            "requires_user_input": False,
            "question": None,
            "segment_basis_features": segment_basis_features,
            "segment_names": segment_names,
            "requested_segment_count": requested_segment_count,
            "conversion_from_persona": conversion_from_persona,
            "conversion_to_persona": conversion_to_persona,
        }
        if intent == "report":
            plan["plan"] = ["eda", "feature_engineering", "segmentation", "explainability", "recommendation", "report"]
        elif intent == "segmentation":
            plan["plan"] = ["feature_engineering", "segmentation", "explainability", "recommendation"]
        elif intent == "recommendation":
            plan["plan"] = ["feature_engineering", "segmentation", "explainability", "recommendation"]
        elif intent == "data_query":
            if segment_names or segment_basis_features or any(term in (query or "").lower() for term in ["segment", "persona", "priority", "regular", "dormant"]):
                plan["plan"] = ["feature_engineering", "segmentation", "query"]
            else:
                plan["plan"] = ["query"]
        else:
            plan["plan"] = ["query"]
        if intent in {"recommendation", "segmentation"} and not segment_basis_features:
            plan["segment_basis_features"] = ["AvgBalance", "TransactionCount", "TotalSpent"]
        return plan

    def plan(self, query: str):
        fallback = self._heuristic_plan(query)
        if not self.client or not GEMINI_MODEL or types is None:
            return fallback
        prompt = f"""
You are an AI Planner for a Retail Banking Customer Intelligence platform.

Return ONLY valid JSON.

Your job is to create an execution plan and extract structured fields. Do not answer the user's question.

Available agents:
- query
- eda
- feature_engineering
- segmentation
- explainability
- recommendation
- report

Return this schema:
{{
  "intent": "data_query | eda | segmentation | recommendation | report | query",
  "plan": ["agent1", "agent2"],
  "target_persona": null,
  "filters": {{
    "gender": null,
    "location": null,
    "min_transaction": null,
    "max_transaction": null
  }},
  "requires_user_input": false,
  "question": null,
  "segment_basis_features": ["AvgBalance"],
  "segment_names": ["Priority Customers", "Regular Customers"],
  "requested_segment_count": 4,
  "conversion_from_persona": null,
  "conversion_to_persona": null
}}

Rules:
1. Extract the primary intent.
2. For segmentation, infer the basis features from the user's wording.
3. If the user names segments such as priority, regular, dormant, keep the order they appear.
4. If the user requests a comparison like priority vs regular customers, include segmentation before query.
5. If the query is under-specified, use sensible defaults rather than blocking the workflow.
6. Only ask a clarification question when a key business detail is truly missing and no safe default exists.

User Query:
{query}
"""
        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            result = json.loads(response.text)
            for key, value in fallback.items():
                result.setdefault(key, value)
            return result
        except Exception:
            return fallback