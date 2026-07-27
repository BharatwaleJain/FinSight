from __future__ import annotations
import pandas as pd

from backend.state import FinSightState
from backend.tools.query_engine import *

class QueryAgent:
    def __init__(self):
        self.engine = QueryEngine()

    def run(self, state: FinSightState):
        print("Running Query Agent...")
        df = state.bank_df.copy() if state.bank_df is not None else pd.DataFrame()
        if df.empty:
            state.response = "No bank transaction data is loaded."
            state.query_result = pd.DataFrame()
            return state
        filters = state.filters or {}
        gender = filters.get("gender")
        if gender:
            df = self.engine.filter_gender(df, gender)
        location = filters.get("location")
        if location:
            df = self.engine.filter_location(df, location)
        min_amount = filters.get("min_transaction")
        if min_amount is not None:
            df = self.engine.transaction_above(df, float(min_amount))
        max_amount = filters.get("max_transaction")
        if max_amount is not None:
            df = df[df["TransactionAmount (INR)"] <= float(max_amount)]
        query = (state.query or "").lower()
        segment_aware = self.engine.infer_segment_query(query) and state.segments is not None and not state.segments.empty
        customer_features = state.transaction_features if state.transaction_features is not None and not state.transaction_features.empty else None
        if segment_aware:
            metric_col = self.engine.detect_metric(query)
            personas = None
            if "priority" in query and "regular" in query:
                personas = ["Priority Customers", "Regular Customers"]
            elif "priority" in query and "dormant" in query:
                personas = ["Priority Customers", "Dormant Customers"]
            elif "regular" in query and "dormant" in query:
                personas = ["Regular Customers", "Dormant Customers"]
            if any(term in query for term in ["count", "how many"]):
                frame = self.engine.persona_counts(df, state.segments, customer_features=customer_features)
                state.query_result = frame
                state.response = frame.to_string(index=False)
                return state
            frame = self.engine.compare_personas(
                df,
                state.segments,
                metric_col=metric_col,
                personas=personas,
                customer_features=customer_features,
            )
            state.query_result = frame
            state.response = self.engine.summary_text_from_metric_frame(frame, metric_col)
            return state
        INTENT_MAP = {
            "top_balance": lambda d: self.engine.top_balances(d),
            "average_balance": lambda d: self.engine.average_balance(d),
            "average_transaction": lambda d: self.engine.average_transaction(d),
        }
        handler = INTENT_MAP.get(state.intent.lower())
        if handler:
            result = handler(df)
            state.query_result = result
            if isinstance(result, pd.DataFrame):
                state.response = result.head(10).to_string(index=False)
            else:
                state.response = str(result)
        else:
            state.query_result = df
            state.response = df.head(10).to_string(index=False) if not df.empty else "No matching rows found."
        return state