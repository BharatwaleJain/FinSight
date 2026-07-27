from backend.state import FinSightState
from backend.tools.report import ReportGenerator
from backend.llm.groq import GroqGenerator

class ReportAgent:
    def __init__(self):
        self.generator = ReportGenerator()
        self.llm = GroqGenerator()

    def run(self, state: FinSightState):
        print("Running Report Agent...")
        state.report = self.generator.generate(state)
        state.response = self.llm.generate(state)
        return state