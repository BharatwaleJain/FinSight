from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import pandas as pd

# Expected Schemas
BANK_COLUMNS = {
    "TransactionID",
    "CustomerID",
    "CustomerDOB",
    "CustGender",
    "CustLocation",
    "CustAccountBalance",
    "TransactionDate",
    "TransactionTime",
    "TransactionAmount (INR)",
}
CREDIT_COLUMNS = {
    "Sl_No",
    "Customer Key",
    "Avg_Credit_Limit",
    "Total_Credit_Cards",
    "Total_visits_bank",
    "Total_visits_online",
    "Total_calls_made",
}

# Quality Report
@dataclass
class DataQualityReport:
    dataset_name: str
    rows_before: int
    rows_after: int
    duplicates_removed: int
    missing_values: Dict[str, int]
    datatype_summary: Dict[str, str]
    def summary(self):
        return {
            "dataset": self.dataset_name,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "duplicates_removed": self.duplicates_removed,
            "missing_values": self.missing_values,
            "dtypes": self.datatype_summary,
        }

# Validation
def validate_schema(df: pd.DataFrame, expected_columns: set, dataset_name: str):
    missing = expected_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{dataset_name} missing columns:\n{sorted(missing)}"
        )

# Cleaning Bank Transactions
def clean_bank_transactions(df: pd.DataFrame):
    validate_schema(df, BANK_COLUMNS, "Bank Transactions")
    report = DataQualityReport(
        dataset_name="Bank Transactions",
        rows_before=len(df),
        rows_after=0,
        duplicates_removed=0,
        missing_values={},
        datatype_summary={},
    )
    duplicates = df.duplicated().sum()
    if duplicates:
        df = df.drop_duplicates()
    report.duplicates_removed = duplicates
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    df["CustomerDOB"] = pd.to_datetime(
        df["CustomerDOB"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    today = pd.Timestamp.today().normalize()
    df.loc[df["CustomerDOB"] > today, "CustomerDOB"] = pd.NaT
    df.loc[
        df["CustomerDOB"] < (today - pd.DateOffset(years=110)),
        "CustomerDOB",
    ] = pd.NaT
    df["CustGender"] = (
        df["CustGender"]
        .fillna("Unknown")
        .astype(str)
        .str.upper()
        .str.strip()
    )
    df["CustLocation"] = (
        df["CustLocation"]
        .fillna("Unknown")
        .astype(str)
        .str.title()
    )
    df["CustAccountBalance"] = (
        df["CustAccountBalance"]
        .fillna(0)
    )
    df["TransactionAmount (INR)"] = (
        df["TransactionAmount (INR)"]
        .fillna(0)
    )
    report.rows_after = len(df)
    report.missing_values = (
        df.isna()
        .sum()
        .to_dict()
    )
    report.datatype_summary = (
        df.dtypes
        .astype(str)
        .to_dict()
    )
    return df, report

# Cleaning Credit Dataset
def clean_credit_customers(df: pd.DataFrame):
    validate_schema(
        df,
        CREDIT_COLUMNS,
        "Credit Customers",
    )
    report = DataQualityReport(
        dataset_name="Credit Customers",
        rows_before=len(df),
        rows_after=0,
        duplicates_removed=0,
        missing_values={},
        datatype_summary={},
    )
    duplicates = df.duplicated().sum()
    if duplicates:
        df = df.drop_duplicates()
    report.duplicates_removed = duplicates
    numeric_cols = [
        "Avg_Credit_Limit",
        "Total_Credit_Cards",
        "Total_visits_bank",
        "Total_visits_online",
        "Total_calls_made",
    ]
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    report.rows_after = len(df)
    report.missing_values = (
        df.isna()
        .sum()
        .to_dict()
    )
    report.datatype_summary = (
        df.dtypes
        .astype(str)
        .to_dict()
    )
    return df, report

# Print Quality Report
def print_report(report: DataQualityReport):
    print(report.dataset_name.upper())
    print(f"Rows Before : {report.rows_before}")
    print(f"Rows After  : {report.rows_after}")
    print(f"Duplicates  : {report.duplicates_removed}")
    print("-" * 50)
    print("Missing Values")
    for k, v in report.missing_values.items():
        print(f"{k:<25}{v}")
    print("-" * 50)
    print("Data Types")
    for k, v in report.datatype_summary.items():
        print(f"{k:<25}{v}")
    print("-" * 50, "\n")