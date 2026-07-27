from __future__ import annotations

from backend.state import FinSightState
from backend.tools.promotion import *
from backend.tools.recommendation import *

class RecommendationAgent:
    def __init__(self):
        self.engine = RecommendationEngine()

    def _detect_conversion_request(self, state: FinSightState):
        query = (state.query or "").lower()
        from_persona = state.conversion_from_persona
        to_persona = state.conversion_to_persona
        if from_persona and to_persona:
            return from_persona, to_persona
        if any(word in query for word in ["convert", "upgrade", "move", "promotion", "retain", "upsell"]):
            if "regular" in query:
                from_persona = "Regular Customers"
            elif "dormant" in query:
                from_persona = "Dormant Customers"
            elif "at risk" in query:
                from_persona = "At Risk Customers"
            if "priority" in query or "premium" in query:
                to_persona = "Priority Customers"
            elif "high value" in query:
                to_persona = "High Value Customers"
        if from_persona and to_persona:
            return from_persona, to_persona
        return None, None

    def run(self, state: FinSightState):
        print("Running Recommendation Agent...")
        if state.segments is None or state.segments.empty:
            state.recommendations = {}
            return state
        conversion_from, conversion_to = self._detect_conversion_request(state)
        if conversion_from and conversion_to:
            candidates = rank_upgrade_candidates(
                state.segments,
                from_persona=conversion_from,
                to_persona=conversion_to,
                feature_columns=state.segment_basis_features or state.segment_evaluation.get("feature_columns", []),
                top_n=10,
            )
            state.conversion_opportunities = candidates
            state.recommendations = {
                "mode": "conversion",
                "from_persona": conversion_from,
                "to_persona": conversion_to,
                "candidates": format_upgrade_recommendations(candidates),
                "details": candidates.to_dict(orient="records"),
            }
            return state
        if state.target_persona:
            segment_df = state.segments[
                state.segments["Persona"].astype(str).str.lower() == state.target_persona.lower()
            ].copy()
            if segment_df.empty:
                state.recommendations = {
                    "mode": "persona",
                    "persona": state.target_persona,
                    "rules": [],
                }
                return state
            state.recommendations = {
                "mode": "persona",
                "persona": state.target_persona,
                "profile": self.engine.build_segment_profile(segment_df),
                "rules": self.engine.generate(segment_df)["rules"],
            }
            return state
        if state.intent == "report":
            results = self.engine.generate_all(state.segments)
            state.recommendations = results
            return state
        persona_results = {}
        for persona, group in state.segments.groupby("Persona"):
            persona_results[str(persona)] = self.engine.generate(group)
        state.recommendations = persona_results
        return state