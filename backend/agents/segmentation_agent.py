from __future__ import annotations
from datetime import datetime
import plotly.express as px
import pandas as pd

from backend.config import OUTPUT_DIR
from backend.state import FinSightState
from backend.tools.explainability import *
from backend.tools.segmentation import *
from backend.utils import save_dataframe

class ExplainabilityAgent:
    def run(self, state: FinSightState):
        print("Running Explainability Agent...")
        feature_columns = state.segment_evaluation.get("feature_columns") or state.segment_basis_features
        if not feature_columns:
            feature_columns = infer_requested_features(state.query, state.segments.columns.tolist())
        feature_columns = [
            col for col in feature_columns
            if col in state.segments.columns
        ]
        if not feature_columns:
            print("No valid feature columns found for explainability.")
            state.segment_explanations = pd.DataFrame()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_columns = [
            "CustomerID","Cluster","Persona","SegmentRank","AvgBalance",
            "AvgTransaction","TransactionCount","TotalSpent",
            "TransactionsPerDay","WeekendRatio","Age",
            "z_distance","explanation",
        ]
        export_columns=[c for c in export_columns if c in state.segments.columns]
        export_df=state.segments[export_columns].sample(n=min(100, len(state.segments)), random_state=42)
        export_path=OUTPUT_DIR / f"segments_{timestamp}.csv"
        state.segments_csv_path=save_dataframe(export_df, export_path)
        segments_for_explanation = (
            state.segments.sample(n=min(100, len(state.segments)), random_state=42)
            if len(state.segments) > 100
            else state.segments
        )
        explanations = build_explainability_frame(segments_for_explanation, feature_columns=feature_columns, top_n=3)
        state.segment_explanations = explanations
        if not explanations.empty:
            state.segments = state.segments.merge(
                explanations[["CustomerID", "z_distance", "explanation"]],
                on="CustomerID",
                how="left",
            )
        return state

class SegmentationAgent:
    def run(self, state: FinSightState):
        print("Running Segmentation...")
        if state.transaction_features is None or state.transaction_features.empty:
            raise ValueError("transaction_features are required before segmentation can run.")
        requested_features = (
            state.segment_basis_features
            or infer_requested_features(state.query, state.transaction_features.columns.tolist())
        )
        feature_columns = requested_features or infer_requested_features(
            state.query,
            state.transaction_features.columns.tolist(),
        )
        if not feature_columns:
            feature_columns = infer_requested_features(None, state.transaction_features.columns.tolist())
        requested_count = state.requested_segment_count or infer_requested_segment_count(state.query)
        segment_names = state.segment_names or infer_segment_names(state.query)
        print("Evaluating segmentation...")
        feature_columns = requested_features
        chosen_k = requested_count or 4
        segmentation_df = state.transaction_features.sample(n=min(100, len(state.transaction_features)), random_state=42).copy()
        print("Running KMeans...")
        segmented, model = segment_transaction_customers(
            segmentation_df,
            feature_columns=feature_columns,
            n_clusters=chosen_k,
        )
        segmented, personas = assign_personas(
            segmented,
            segment_names=segment_names,
            basis_features=feature_columns,
        )
        state.segment_model = model
        state.segment_scaler = None
        state.segment_basis_features = feature_columns
        state.requested_segment_count = requested_count
        state.segment_names = segment_names
        state.segment_evaluation = {
            "feature_columns": feature_columns,
            "chosen_k": chosen_k,
            "persona_order": personas,
        }
        state.segments = segmented
        state.persona_mapping = personas
        state.segment_summary = {
            "counts": segmented["Persona"].value_counts().to_dict(),
            "profiles": summarize_personas(segmented),
            "evaluation": state.segment_evaluation,
        }
        plot_df = state.segments.sample(n=min(2000, len(state.segments)), random_state=42)
        valid_features = [
            col for col in feature_columns
            if col in plot_df.columns
        ]
        numeric_columns = [
            c for c in plot_df.columns
            if pd.api.types.is_numeric_dtype(plot_df[c])
            and c not in ["Cluster", "SegmentRank"]
        ]
        if len(valid_features) >= 2:
            x_feature = valid_features[0]
            y_feature = valid_features[1]
        elif len(valid_features) == 1:
            x_feature = valid_features[0]
            y_feature = next(
                c for c in numeric_columns
                if c != x_feature
            )
        else:
            x_feature = numeric_columns[0]
            y_feature = numeric_columns[1]
        fig=px.scatter(
            plot_df,
            x=x_feature,
            y=y_feature,
            color="Persona",
            hover_data=["CustomerID"],
            title="Customer Segmentation"
        )
        state.plots["segment_scatter"]=fig
        counts = state.segments["Persona"].value_counts().reset_index()
        counts.columns = ["Persona","Customers"]
        fig = px.bar(
            counts,
            x="Persona",
            y="Customers"
        )
        state.plots["segment_counts"] = fig
        print(segmented["Persona"].value_counts())
        return state

class SegmentationAgent:
    def run(self, state: FinSightState):
        print("Running Segmentation...")
        if state.transaction_features is None or state.transaction_features.empty:
            raise ValueError("transaction_features are required before segmentation can run.")
        requested_features = (
            state.segment_basis_features
            or infer_requested_features(state.query, state.transaction_features.columns.tolist())
        )
        feature_columns = requested_features or infer_requested_features(
            state.query,
            state.transaction_features.columns.tolist(),
        )
        if not feature_columns:
            feature_columns = infer_requested_features(None, state.transaction_features.columns.tolist())
        requested_count = state.requested_segment_count or infer_requested_segment_count(state.query)
        segment_names = state.segment_names or infer_segment_names(state.query)
        print("Evaluating segmentation...")
        feature_columns = requested_features
        chosen_k = requested_count or 4
        segmentation_df = state.transaction_features.sample(n=min(100, len(state.transaction_features)), random_state=42).copy()
        print("Running KMeans...")
        segmented, model = segment_transaction_customers(
            segmentation_df,
            feature_columns=feature_columns,
            n_clusters=chosen_k,
        )
        segmented, personas = assign_personas(
            segmented,
            segment_names=segment_names,
            basis_features=feature_columns,
        )
        state.segment_model = model
        state.segment_scaler = None
        state.segment_basis_features = feature_columns
        state.requested_segment_count = requested_count
        state.segment_names = segment_names
        state.segment_evaluation = {
            "feature_columns": feature_columns,
            "chosen_k": chosen_k,
            "persona_order": personas,
        }
        state.segments = segmented
        state.persona_mapping = personas
        state.segment_summary = {
            "counts": segmented["Persona"].value_counts().to_dict(),
            "profiles": summarize_personas(segmented),
            "evaluation": state.segment_evaluation,
        }
        plot_df = state.segments.sample(n=min(100, len(state.segments)), random_state=42)
        valid_features = [
            col for col in feature_columns
            if col in plot_df.columns
        ]
        numeric_columns = [
            c for c in plot_df.columns
            if pd.api.types.is_numeric_dtype(plot_df[c])
            and c not in ["Cluster", "SegmentRank"]
        ]
        if len(valid_features) >= 2:
            x_feature = valid_features[0]
            y_feature = valid_features[1]
        elif len(valid_features) == 1:
            x_feature = valid_features[0]
            y_feature = next(
                c for c in numeric_columns
                if c != x_feature
            )
        else:
            x_feature = numeric_columns[0]
            y_feature = numeric_columns[1]
        fig=px.scatter(
            plot_df,
            x=x_feature,
            y=y_feature,
            color="Persona",
            hover_data=["CustomerID"],
            title="Customer Segmentation"
        )
        state.plots["segment_scatter"]=fig
        counts = state.segments["Persona"].value_counts().reset_index()
        counts.columns = ["Persona","Customers"]
        fig = px.bar(
            counts,
            x="Persona",
            y="Customers"
        )
        state.plots["segment_counts"] = fig
        print(segmented["Persona"].value_counts())
        return state