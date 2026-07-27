from backend.state import FinSightState
from backend.tools.eda import *
from backend.tools.visualization import *

class EDAAgent:
    def run(self, state: FinSightState):
        print("Running EDA Agent...")

        # Bank Dataset
        bank = state.bank_df
        state.eda_results["bank"] = {
            "summary": dataset_summary(bank),
            "missing": missing_values(bank),
            "statistics": numerical_statistics(bank),
            "categorical": categorical_statistics(bank),
            "outliers": detect_outliers(bank),
        }
        corr = correlation_matrix(bank)
        state.plots["bank_transaction_hist"] = histogram(
            bank,
            "TransactionAmount (INR)",
        )
        state.plots["bank_balance_hist"] = histogram(
            bank,
            "CustAccountBalance",
        )
        state.plots["bank_gender"] = bar_chart(
            bank,
            "CustGender",
        )
        if not corr.empty:
            state.plots["bank_corr"] = heatmap(corr)

        # Credit Dataset
        credit = state.credit_df
        state.eda_results["credit"] = {
            "summary": dataset_summary(credit),
            "missing": missing_values(credit),
            "statistics": numerical_statistics(credit),
            "categorical": categorical_statistics(credit),
            "outliers": detect_outliers(credit),
        }
        corr = correlation_matrix(credit)
        state.plots["credit_limit"] = histogram(
            credit,
            "Avg_Credit_Limit",
        )
        state.plots["credit_cards"] = histogram(
            credit,
            "Total_Credit_Cards",
        )
        if not corr.empty:
            state.plots["credit_corr"] = heatmap(corr)

        print("EDA Complete")
        return state