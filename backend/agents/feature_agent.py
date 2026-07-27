from backend.state import FinSightState
from backend.tools.feature_engineering import *

class FeatureEngineeringAgent:
    def run(self, state: FinSightState):
        print("Running Feature Engineering...")
        state.transaction_features = build_transaction_features(
            state.bank_df
        )
        state.credit_features = build_credit_features(
            state.credit_df
        )
        print(
            "Transaction Features:",
            state.transaction_features.shape,
        )
        print(
            "Credit Features:",
            state.credit_features.shape,
        )
        return state