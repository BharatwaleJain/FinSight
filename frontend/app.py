from __future__ import annotations
import json
import uuid
import sys
from pathlib import Path
import pandas as pd
import plotly.io as pio
import requests
import streamlit as st

import os
from dotenv import load_dotenv
load_dotenv()
API_BASE = os.getenv("API_BASE")
SESSION_ID = os.getenv("SESSION_ID")
st.session_state.session_id = SESSION_ID

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

st.set_page_config(page_title="FinSight", layout="wide")
st.title("FinSight AI Banking Agent")
st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_response" not in st.session_state:
    st.session_state.last_response = {}
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

def _fetch_segments(API_BASE: str, session_id: str):
    try:
        resp = requests.get(f"{API_BASE}/segments/{session_id}", timeout=30)
        if resp.status_code != 200:
            return None, f"Segments unavailable ({resp.status_code})"
        payload = resp.json()
        records = payload.get("records", [])
        if records:
            return pd.DataFrame(records), None
        return pd.DataFrame(), None
    except Exception as exc:
        return None, str(exc)

def _fetch_plot(API_BASE: str, session_id: str, plot_name: str):
    try:
        resp = requests.get(f"{API_BASE}/plot/{session_id}/{plot_name}", timeout=30)
        if resp.status_code != 200:
            return None
        fig_json = resp.json()
        return pio.from_json(json.dumps(fig_json))
    except Exception:
        return None

query = st.chat_input("Ask about segmentation, recommendations, reports or customer comparisons...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    payload = {"session_id": st.session_state.session_id, "query": query}

    try:
        resp = requests.post(f"{API_BASE}/chat", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.last_response = data
        answer = data.get("response") or ""
        if data.get("requires_user_input") and data.get("question"):
            answer = f"{answer}\n\n**Follow-up needed:** {data['question']}"
        st.session_state.messages.append({"role": "assistant", "content": answer})

        with st.chat_message("assistant"):
            st.markdown(answer)

            if data.get("recommendations"):
                st.subheader("Recommendations")
                recs = data["recommendations"]
                if isinstance(recs, dict) and recs.get("mode") == "conversion":
                    st.write(f"Upgrade path: {recs.get('from_persona')} → {recs.get('to_persona')}")
                    st.write(recs.get("candidates", []))
                elif isinstance(recs, dict):
                    for persona, payload in recs.items():
                        st.markdown(f"**{persona}**")
                        if isinstance(payload, dict) and payload.get("rules"):
                            for rule in payload["rules"]:
                                st.write(f"- {rule['recommendation']} — {rule['why']}")
                        else:
                            st.write(payload)
                elif isinstance(recs, list):
                    for item in recs:
                        st.write(f"- {item}")
                else:
                    st.write(recs)

            if data.get("explanations"):
                st.subheader("Explainability")
                exp_df = pd.DataFrame(data["explanations"])
                if not exp_df.empty:
                    show_cols = [col for col in ["CustomerID", "Persona", "z_distance", "explanation"] if col in exp_df.columns]
                    st.dataframe(exp_df[show_cols], use_container_width=True)

            if data.get("conversion_opportunities"):
                st.subheader("Upgrade Candidates")
                opp_df = pd.DataFrame(data["conversion_opportunities"])
                if not opp_df.empty:
                    st.dataframe(opp_df, use_container_width=True)

            if data.get("segments_csv_path"):
                st.subheader("Segments Table")
                seg_df, err = _fetch_segments(API_BASE, st.session_state.session_id)
                if err:
                    st.warning(err)
                elif seg_df is not None:
                    st.dataframe(seg_df, use_container_width=True)

            plot_names = data.get("plot_names") or []
            if plot_names:
                st.subheader("Plots")
                for plot_name in plot_names:
                    fig = _fetch_plot(API_BASE, st.session_state.session_id, plot_name)
                    if fig is not None:
                        st.markdown(f"**{plot_name}**")
                        st.plotly_chart(fig, use_container_width=True)

    except Exception as exc:
        error_msg = f"Request failed: {exc}"
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        with st.chat_message("assistant"):
            st.error(error_msg)