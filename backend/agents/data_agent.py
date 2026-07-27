from pathlib import Path
import pandas as pd

from backend.config import BANK_DATASET, CREDIT_DATASET, BANK_PROCESSED, CREDIT_PROCESSED
from backend.state import FinSightState
from backend.tools.preprocessing import *

class DataAgent:
    def __init__(self):
        self.bank_path = Path(BANK_DATASET)
        self.credit_path = Path(CREDIT_DATASET)

    def save_processed_data(self, bank_df, credit_df):
        bank_df.to_parquet(BANK_PROCESSED, index=False)
        credit_df.to_parquet(CREDIT_PROCESSED, index=False)

    def run(self, state: FinSightState):
        if BANK_PROCESSED.exists() and CREDIT_PROCESSED.exists():
            print("Loading Cleaned Datasets...")
            bank_df = pd.read_parquet(BANK_PROCESSED)
            credit_df = pd.read_parquet(CREDIT_PROCESSED)
            state.bank_df = bank_df
            state.credit_df = credit_df
            state.quality_reports = {}
        else:
            print("Loading Datasets...")
            if not self.bank_path.exists():
                raise FileNotFoundError(self.bank_path)
            if not self.credit_path.exists():
                raise FileNotFoundError(self.credit_path)
            bank_df = pd.read_csv(
                self.bank_path,
                low_memory=False,
            )
            credit_df = pd.read_csv(
                self.credit_path,
                low_memory=False,
            )
            print("Cleaning Datasets...")
            bank_df, bank_report = clean_bank_transactions(bank_df)
            credit_df, credit_report = clean_credit_customers(credit_df)
            self.save_processed_data(bank_df, credit_df)
            state.bank_df = bank_df
            state.credit_df = credit_df
            state.quality_reports["bank"] = bank_report
            state.quality_reports["credit"] = credit_report
            print_report(bank_report)
            print_report(credit_report)
        return state