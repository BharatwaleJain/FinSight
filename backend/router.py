from __future__ import annotations

from backend.agents.query_agent import QueryAgent
from backend.agents.eda_agent import EDAAgent
from backend.agents.feature_agent import FeatureEngineeringAgent
from backend.agents.segmentation_agent import ExplainabilityAgent, SegmentationAgent
from backend.agents.recommendation_agent import RecommendationAgent
from backend.agents.report_agent import ReportAgent

DEPENDENCIES = {
    "query": [],
    "eda": [],
    "feature_engineering": [],
    "segmentation": ["feature_engineering"],
    "explainability": ["segmentation"],
    "recommendation": ["feature_engineering", "segmentation", "explainability"],
    "report": ["eda", "feature_engineering", "segmentation", "explainability", "recommendation"],
}

class Router:
    def __init__(self):
        self.agent_map = {
            "query": QueryAgent,
            "eda": EDAAgent,
            "feature_engineering": FeatureEngineeringAgent,
            "segmentation": SegmentationAgent,
            "explainability": ExplainabilityAgent,
            "recommendation": RecommendationAgent,
            "report": ReportAgent,
        }

    def _resolve_dependencies(self, plan):
        execution_plan = []
        visited = set()
        def dfs(task):
            if task in visited:
                return
            visited.add(task)
            for dependency in DEPENDENCIES.get(task, []):
                dfs(dependency)
            execution_plan.append(task)
        for task in plan:
            dfs(task)
        return execution_plan

    def execute(self, state):
        execution_plan = self._resolve_dependencies(state.plan)
        print("Execution Plan:", execution_plan)
        for task in execution_plan:
            agent_cls = self.agent_map.get(task)
            if agent_cls is None:
                continue
            state = agent_cls().run(state)
        return state