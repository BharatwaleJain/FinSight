from __future__ import annotations

from backend.agents.data_agent import DataAgent
from backend.llm.gemini import GeminiPlanner
from backend.llm.groq import GroqGenerator
from backend.router import Router
from backend.state import FinSightState

class Orchestrator:
    def __init__(self):
        self.planner = GeminiPlanner()
        self.data_agent = DataAgent()
        self.router = Router()

    def plan(self, state: FinSightState) -> FinSightState:
        plan = self.planner.plan(state.query)
        state.intent = plan.get("intent", state.intent or "")
        state.plan = plan.get("plan", [])
        state.target_persona = plan.get("target_persona") or ""
        state.filters = plan.get("filters") or {}
        state.requires_user_input = bool(plan.get("requires_user_input", False))
        state.question = plan.get("question")
        state.segment_basis_features = plan.get("segment_basis_features") or []
        state.segment_names = plan.get("segment_names") or []
        state.requested_segment_count = plan.get("requested_segment_count")
        state.conversion_from_persona = plan.get("conversion_from_persona")
        state.conversion_to_persona = plan.get("conversion_to_persona")
        return state

    def run_planned(self, state: FinSightState) -> FinSightState:
        if state.requires_user_input:
            state.response = state.question or "I need more details to proceed further."
            return state
        state = self.data_agent.run(state)
        state = self.router.execute(state)
        if not isinstance(state.response, str):
            state.response = GroqGenerator().generate(state)
        return state

    def run(self, state: FinSightState) -> FinSightState:
        state = self.plan(state)
        return self.run_planned(state)