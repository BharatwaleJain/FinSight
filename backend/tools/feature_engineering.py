from __future__ import annotations
import pandas as pd

# Transaction Dataset
def build_transaction_features(df: pd.DataFrame):
    df = df.copy()
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"],
        errors="coerce"
    )
    df["CustomerDOB"] = pd.to_datetime(
        df["CustomerDOB"],
        errors="coerce"
    )
    df["TransactionTime"] = (
        df["TransactionTime"]
        .astype(str)
        .str.zfill(6)
    )
    df["Hour"] = df["TransactionTime"].str[:2].astype(int)
    df["Weekday"] = df["TransactionDate"].dt.day_name()
    df["IsWeekend"] = df["TransactionDate"].dt.weekday >= 5
    today = pd.Timestamp.today().normalize()
    df["Age"] = (
        ((today - df["CustomerDOB"]).dt.days / 365.25)
        .round()
    )
    grouped = (
        df.groupby("CustomerID")
        .agg(
            AvgBalance=("CustAccountBalance", "mean"),
            MaxBalance=("CustAccountBalance", "max"),
            AvgTransaction=("TransactionAmount (INR)", "mean"),
            TotalSpent=("TransactionAmount (INR)", "sum"),
            TransactionCount=("TransactionID", "count"),
            ActiveDays=("TransactionDate", "nunique"),
            WeekendRatio=("IsWeekend", "mean"),
            AvgHour=("Hour", "mean")
        )
        .reset_index()
    )
    age_df = (
        df.groupby("CustomerID")["Age"]
        .first()
        .reset_index()
    )
    grouped = grouped.merge(
        age_df,
        on="CustomerID",
        how="left",
    )
    grouped["Age"] = grouped["Age"].fillna(
        grouped["Age"].median()
    )
    grouped["TransactionsPerDay"] = (
        grouped["TransactionCount"] / grouped["ActiveDays"].clip(lower=1)
    )
    return grouped

# Credit Dataset
def build_credit_features(df: pd.DataFrame):
    df = df.copy()
    df["DigitalScore"] = (
        df["Total_visits_online"] /
        (
            df["Total_visits_bank"] +
            df["Total_calls_made"] +
            df["Total_visits_online"]
        ).clip(lower=1)
    )
    df["EngagementScore"] = (
        df["Total_visits_bank"] +
        df["Total_visits_online"] +
        df["Total_calls_made"]
    )
    df["RelationshipScore"] = (
        df["Avg_Credit_Limit"] *
        df["Total_Credit_Cards"]
    )
    return df