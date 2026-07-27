from __future__ import annotations
import json
from groq import Groq

from backend.config import GROQ_API_KEY, GROQ_MODEL
from backend.utils import safe_to_string

class GroqGenerator:
    def __init__(self):
        self.client = None
        self.client = Groq(api_key=GROQ_API_KEY)

    def _fallback_generate(self, state) -> str:
        lines = [f"Business summary for: {state.query or 'N/A'}", ""]
        if state.segment_summary:
            lines.append("Segment summary:")
            counts = state.segment_summary.get("counts") or {}
            for persona, count in counts.items():
                lines.append(f"- {persona}: {count} customer(s)")
        if state.recommendations:
            lines.append("")
            lines.append("Recommendations:")
            recs = state.recommendations
            if isinstance(recs, dict) and recs.get("mode") == "conversion":
                lines.append(f"- Upgrade path: {recs.get('from_persona')} -> {recs.get('to_persona')}")
                for item in recs.get("candidates", [])[:5]:
                    lines.append(f"  - {item}")
            elif isinstance(recs, dict):
                for persona, payload in recs.items():
                    if isinstance(payload, dict) and "rules" in payload:
                        lines.append(f"- {persona}:")
                        for rule in payload["rules"][:3]:
                            lines.append(f"  - {rule['recommendation']} ({rule['why']})")
            else:
                lines.append(safe_to_string(recs))
        if state.segment_explanations is not None and not state.segment_explanations.empty:
            lines.append("")
            lines.append("Explainability:")
            for _, row in state.segment_explanations.head(5).iterrows():
                lines.append(f"- Customer {row.get('CustomerID')}: {row.get('explanation')}")
        if state.conversion_opportunities is not None and not state.conversion_opportunities.empty:
            lines.append("")
            lines.append("Upgrade opportunities:")
            for _, row in state.conversion_opportunities.head(5).iterrows():
                lines.append(f"- Customer {row.get('CustomerID')}: {row.get('gap_summary')}")
        return "\n".join(lines).strip()

    def generate(self, state):
        prompt = f"""
You are a Senior Retail Banking Business Analyst.

The following analysis has already been completed by deterministic Python agents.

Do NOT invent any statistics.
Do NOT change any numbers.
Only explain the results in clear business language.

User Request:
{state.query}

Intent:
{state.intent}

Segment Summary:
{json.dumps(state.segment_summary, default=str)}

Segment Evaluation:
{json.dumps(state.segment_evaluation, default=str)}

Recommendations:
{json.dumps(state.recommendations, default=str)}

Explainability Preview:
{safe_to_string(state.segment_explanations)}

Conversion Opportunities Preview:
{safe_to_string(state.conversion_opportunities)}

EDA Highlights:
{json.dumps(state.eda_results, default=str)}

Instructions:
- If the intent is "report", write a professional report with:
  1. Executive Summary
  2. Customer Insights
  3. Business Recommendations
  4. Conclusion
- If the intent is "recommendation", briefly explain why the recommendations are suitable.
- If the intent is "segmentation", explain what the identified customer segments indicate.
- If the intent is "query", summarize the query result briefly.
Use ONLY the supplied information.
"""
        if self.client is None or not GROQ_MODEL:
            return self._fallback_generate(state)
        try:
            response = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            content = response.choices[0].message.content
            return content if content else self._fallback_generate(state)
        except Exception:
            return self._fallback_generate(state)