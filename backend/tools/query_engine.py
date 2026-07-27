from __future__ import annotations
import pandas as pd

class QueryEngine:
    def filter_gender(self, df, gender):
        return df[df["CustGender"].astype(str).str.upper() == str(gender).upper()]

    def filter_location(self, df, location):
        return df[df["CustLocation"].astype(str).str.lower() == str(location).lower()]

    def transaction_above(self, df, amount):
        return df[df["TransactionAmount (INR)"] >= float(amount)]

    def top_balances(self, df, n=10):
        return df.sort_values("CustAccountBalance", ascending=False).head(n)

    def average_balance(self, df):
        return float(df["CustAccountBalance"].mean())

    def average_transaction(self, df):
        return float(df["TransactionAmount (INR)"].mean())

    def join_segments(self, bank_df: pd.DataFrame, segments_df: pd.DataFrame | None):
        if segments_df is None or segments_df.empty:
            return bank_df.copy()
        seg = segments_df.copy()
        keep = [col for col in ["CustomerID", "Cluster", "Persona", "SegmentRank"] if col in seg.columns]
        seg = seg[keep].drop_duplicates("CustomerID")
        return bank_df.merge(seg, on="CustomerID", how="left")

    def join_customer_features(self, features_df: pd.DataFrame, segments_df: pd.DataFrame | None):
        if segments_df is None or segments_df.empty:
            return features_df.copy()
        seg = segments_df.copy()
        keep = [col for col in ["CustomerID", "Cluster", "Persona", "SegmentRank"] if col in seg.columns]
        seg = seg[keep].drop_duplicates("CustomerID")
        return features_df.merge(seg, on="CustomerID", how="left")

    def segment_metric_frame(
        self,
        bank_df: pd.DataFrame,
        segments_df: pd.DataFrame | None,
        metric_col: str = "TransactionAmount (INR)",
        customer_features: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        metric_col = metric_col if metric_col in bank_df.columns else "TransactionAmount (INR)"
        if customer_features is not None and not customer_features.empty:
            joined = self.join_customer_features(customer_features, segments_df)
            if "Persona" not in joined.columns:
                raise ValueError("Segment-aware query requested but no Persona column is available.")
            if metric_col in joined.columns:
                grouped = (
                    joined.groupby("Persona")
                    .agg(
                        Average=(metric_col, "mean"),
                        Median=(metric_col, "median"),
                        Count=("CustomerID", "nunique"),
                        Total=(metric_col, "sum"),
                    )
                    .reset_index()
                    .sort_values("Average", ascending=False)
                )
                return grouped
        joined = self.join_segments(bank_df, segments_df)
        if "Persona" not in joined.columns:
            raise ValueError("Segment-aware query requested but no Persona column is available.")
        grouped = (
            joined.groupby("Persona")
            .agg(
                Average=(metric_col, "mean"),
                Median=(metric_col, "median"),
                Count=(metric_col, "count"),
                Total=(metric_col, "sum"),
            )
            .reset_index()
            .sort_values("Average", ascending=False)
        )
        return grouped

    def compare_personas(
        self,
        bank_df: pd.DataFrame,
        segments_df: pd.DataFrame | None,
        metric_col: str = "TransactionAmount (INR)",
        personas: list[str] | None = None,
        customer_features: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        frame = self.segment_metric_frame(
            bank_df,
            segments_df,
            metric_col=metric_col,
            customer_features=customer_features,
        )
        if personas:
            wanted = {p.lower() for p in personas}
            frame = frame[frame["Persona"].astype(str).str.lower().isin(wanted)]
        return frame.reset_index(drop=True)

    def persona_counts(self, bank_df: pd.DataFrame, segments_df: pd.DataFrame | None, customer_features: pd.DataFrame | None = None) -> pd.DataFrame:
        if customer_features is not None and not customer_features.empty:
            joined = self.join_customer_features(customer_features, segments_df)
            if "Persona" not in joined.columns:
                raise ValueError("Segment-aware query requested but no Persona column is available.")
            return (
                joined.groupby("Persona")["CustomerID"]
                .nunique()
                .reset_index(name="Count")
                .sort_values("Count", ascending=False)
                .reset_index(drop=True)
            )
        joined = self.join_segments(bank_df, segments_df)
        if "Persona" not in joined.columns:
            raise ValueError("Segment-aware query requested but no Persona column is available.")
        return (
            joined.groupby("Persona")["CustomerID"]
            .nunique()
            .reset_index(name="Count")
            .sort_values("Count", ascending=False)
            .reset_index(drop=True)
        )

    def detect_metric(self, query: str) -> str:
        q = (query or "").lower()
        if any(term in q for term in ["balance", "account balance"]):
            return "AvgBalance"
        if any(term in q for term in ["transaction size", "transaction amount", "avg transaction", "average transaction"]):
            return "AvgTransaction"
        return "AvgTransaction"

    def infer_segment_query(self, query: str) -> bool:
        q = (query or "").lower()
        segment_words = ["persona", "segment", "priority", "regular", "dormant", "at risk", "high value", "premium", "compare"]
        return any(word in q for word in segment_words)

    def summary_text_from_metric_frame(self, frame: pd.DataFrame, metric_name: str) -> str:
        if frame.empty:
            return "No matching segment rows were found."
        metric_label = metric_name.replace("_", " ")
        parts = []
        for _, row in frame.iterrows():
            persona = row["Persona"]
            avg = row["Average"]
            count = row["Count"]
            parts.append(
                f"{persona}: average {metric_label} = ₹{avg:,.2f} across {int(count)} customer(s)"
            )
        return " | ".join(parts)