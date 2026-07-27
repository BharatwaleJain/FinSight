from __future__ import annotations
import json
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.orchestrator import Orchestrator
from backend.state import FinSightState

app = FastAPI(title="FinSight AI Banking Agent")

orchestrator = Orchestrator()
SESSION_STATE: dict[str, FinSightState] = {}

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)

def _serialize_df(df: pd.DataFrame | None):
    if df is None:
        return None
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))

@app.post("/chat")
def chat(request: ChatRequest):
    session_id = request.session_id.strip()
    state = SESSION_STATE.get(session_id, FinSightState())
    state.query = request.query.strip()
    state = orchestrator.plan(state)
    if state.requires_user_input:
        SESSION_STATE[session_id] = state
        return {
            "response": state.response,
            "requires_user_input": True,
            "question": state.question,
            "segments_csv_path": state.segments_csv_path,
            "plot_names": list(state.plots.keys()),
            "recommendations": state.recommendations,
            "explanations": _serialize_df(state.segment_explanations),
        }
    state = orchestrator.run_planned(state)
    SESSION_STATE[session_id] = state
    response_text = state.response
    if not isinstance(response_text, str):
        if isinstance(response_text, pd.DataFrame):
            response_text = response_text.head(15).to_string(index=False)
        else:
            response_text = str(response_text)
    return {
        "response": response_text,
        "requires_user_input": False,
        "question": None,
        "segments_csv_path": state.segments_csv_path,
        "plot_names": list(state.plots.keys()),
        "recommendations": state.recommendations,
        "explanations": _serialize_df(state.segment_explanations),
        "conversion_opportunities": _serialize_df(state.conversion_opportunities),
        "segment_summary": state.segment_summary,
        "segment_evaluation": state.segment_evaluation,
    }

@app.get("/segments/{session_id}")
def get_segments(session_id: str, download: bool = Query(default=False)):
    state = SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session Not Found")
    if state.segments_csv_path:
        if download:
            return FileResponse(
                path=state.segments_csv_path,
                media_type="text/csv",
                filename=state.segments_csv_path.split("/")[-1],
            )
        df = pd.read_csv(state.segments_csv_path)
        return {
            "path": state.segments_csv_path,
            "rows": len(df),
            "columns": list(df.columns),
            "records": json.loads(df.to_json(orient="records")),
        }
    if state.segments is not None:
        df = state.segments.copy()
        return {
            "path": None,
            "rows": len(df),
            "columns": list(df.columns),
            "records": _serialize_df(df),
        }
    raise HTTPException(status_code=404, detail="No Segments Available for this Session.")

@app.get("/report/{session_id}")
def get_report(session_id: str):
    state = SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session Not Found")
    if state.report is None:
        raise HTTPException(status_code=404, detail="No Report Available for this Session")
    return JSONResponse(content=state.report)

@app.get("/plot/{session_id}/{plot_name}")
def get_plot(session_id: str, plot_name: str):
    state = SESSION_STATE.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session Not Found")
    fig = state.plots.get(plot_name)
    if fig is None:
        raise HTTPException(status_code=404, detail=f"Plot '{plot_name}' Not Found")
    try:
        return JSONResponse(content=fig.to_plotly_json())
    except Exception:
        try:
            return JSONResponse(content=json.loads(fig.to_json()))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Unable to Serialize Plot: {exc}") from exc