from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


def _money(value) -> str:
    if pd.isna(value):
        return "NA"
    return f"₹{float(value):,.0f}"


def _num(value) -> str:
    if pd.isna(value):
        return "NA"
    if float(value).is_integer():
        return f"{int(round(float(value)))}"
    return f"{float(value):.2f}"


@dataclass
class RecommendationEngine:
    premium_balance_threshold: float = 100000.0
    active_threshold: float = 8.0
    high_frequency_threshold: float = 15.0
    low_balance_threshold: float = 15000.0

    def build_segment_profile(self, segment_df: pd.DataFrame) -> dict[str, Any]:
        if segment_df.empty:
            return {}
        numeric_cols = [
            col
            for col in [
                "AvgBalance",
                "AvgTransaction",
                "TransactionCount",
                "TotalSpent",
                "TransactionsPerDay",
                "WeekendRatio",
                "Age",
                "SegmentRank",
            ]
            if col in segment_df.columns
        ]
        summary = segment_df[numeric_cols].mean(numeric_only=True).to_dict()
        summary["Customers"] = int(len(segment_df))
        if "Persona" in segment_df.columns:
            summary["Persona"] = str(segment_df["Persona"].iloc[0])
        return summary

    def _rule_set(self, profile: dict[str, Any]) -> list[dict[str, str]]:
        avg_balance = float(profile.get("AvgBalance", 0) or 0)
        avg_txn = float(profile.get("AvgTransaction", 0) or 0)
        txn_count = float(profile.get("TransactionCount", 0) or 0)
        txn_per_day = float(profile.get("TransactionsPerDay", 0) or 0)
        weekend_ratio = float(profile.get("WeekendRatio", 0) or 0)
        age = float(profile.get("Age", 0) or 0)

        rules: list[dict[str, str]] = []

        if avg_balance >= self.premium_balance_threshold and txn_count >= self.active_threshold:
            rules.append(
                {
                    "trigger": "High balance and active transacting base",
                    "recommendation": "Offer premium credit cards, wealth products, and relationship-manager outreach.",
                    "why": f"Avg balance is {_money(avg_balance)} and transaction count is {_num(txn_count)}.",
                }
            )

        if txn_count >= self.high_frequency_threshold or txn_per_day >= 1.5:
            rules.append(
                {
                    "trigger": "Frequent customer activity",
                    "recommendation": "Launch cashback, fee-waiver, and fast-payment offers to increase retention.",
                    "why": f"Customer transacts frequently with {_num(txn_count)} transactions and {_num(txn_per_day)} transactions/day.",
                }
            )

        if avg_balance < self.low_balance_threshold and txn_count < self.active_threshold:
            rules.append(
                {
                    "trigger": "Low balance and lower activity",
                    "recommendation": "Use savings nudges, low-fee products, and recurring deposit prompts.",
                    "why": f"Avg balance is only {_money(avg_balance)} and activity is relatively low.",
                }
            )

        if weekend_ratio > 0.25:
            rules.append(
                {
                    "trigger": "Weekend heavy behavior",
                    "recommendation": "Promote weekend merchant offers, UPI rewards, and festival campaigns.",
                    "why": f"Weekend transaction share is {_num(weekend_ratio * 100)}%.",
                }
            )

        if 18 <= age <= 35 and txn_per_day >= 0.7:
            rules.append(
                {
                    "trigger": "Young digitally active customer",
                    "recommendation": "Push app-first onboarding, instant credit line offers, and mobile-only perks.",
                    "why": f"Age is {_num(age)} and digital activity is strong.",
                }
            )

        if not rules:
            rules.append(
                {
                    "trigger": "Balanced profile",
                    "recommendation": "Continue engagement with personalized offers, balance alerts, and light cross-sell campaigns.",
                    "why": "The segment is mixed, so a broad but personalized approach is safest.",
                }
            )

        return rules

    def generate_from_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        return {
            "profile": profile,
            "rules": self._rule_set(profile),
        }

    def generate(self, persona_or_profile):
        if isinstance(persona_or_profile, pd.DataFrame):
            profile = self.build_segment_profile(persona_or_profile)
            return self.generate_from_profile(profile)

        if isinstance(persona_or_profile, dict):
            return self.generate_from_profile(persona_or_profile)

        return {
            "profile": {},
            "rules": [
                {
                    "trigger": "Unknown segment",
                    "recommendation": "Review the segment profile before launching offers.",
                    "why": "No usable profile was provided.",
                }
            ],
        }

    def generate_all(self, segments: pd.DataFrame) -> dict[str, Any]:
        if segments is None or segments.empty or "Persona" not in segments.columns:
            return {}
        results = {}
        for persona, group in segments.groupby("Persona"):
            results[str(persona)] = self.generate(group)
        return results