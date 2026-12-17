"""FastAPI service that serves RUL predictions.

Run locally:  uvicorn api.app:app --reload
Docs:         http://localhost:8000/docs  (interactive Swagger UI, generated from the schemas below)
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from apm.config import load_config
from apm.fleet import rank_fleet, readiness_summary, status_for
from apm.predictor import Predictor

CFG = load_config()
STATE: dict = {"requests": 0, "started": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request.
    STATE["predictor"] = Predictor(CFG["artifacts_dir"], os.environ.get("APM_MODEL"))
    yield


app = FastAPI(title="Aircraft Engine RUL Service", version="0.1.0", lifespan=lifespan)


class Cycle(BaseModel):
    cycle: int = Field(..., ge=1)
    sensors: dict[str, float] = Field(..., description="sensor name -> reading, e.g. {'s2': 642.1, ...}")


class EngineHistory(BaseModel):
    engine_id: str
    cycles: list[Cycle] = Field(..., min_length=1)


class FleetRequest(BaseModel):
    engines: list[EngineHistory] = Field(..., min_length=1)


def _to_frame(engines: list[EngineHistory]) -> tuple[pd.DataFrame, dict[int, str]]:
    rows, ids = [], {}
    for i, eng in enumerate(engines, start=1):
        ids[i] = eng.engine_id
        for c in eng.cycles:
            rows.append({"unit": i, "cycle": c.cycle, **c.sensors})
    return pd.DataFrame(rows), ids


def _predict(engines: list[EngineHistory]) -> pd.DataFrame:
    predictor: Predictor = STATE["predictor"]
    df, ids = _to_frame(engines)
    try:
        preds = predictor.predict_latest(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    STATE["requests"] += 1
    preds["engine_id"] = preds["unit"].map(ids)
    return preds


@app.get("/health")
def health():
    return {"status": "ok", "uptime_s": round(time.time() - STATE["started"], 1), "requests": STATE["requests"]}


@app.get("/model")
def model_info():
    p: Predictor = STATE["predictor"]
    return {"model": p.model_name, "required_sensors": p.fb.sensors, "card": p.card}


@app.post("/predict")
def predict(engine: EngineHistory):
    row = _predict([engine]).iloc[0]
    rul = float(row["predicted_rul"])
    return {
        "engine_id": engine.engine_id,
        "last_cycle": int(row["last_cycle"]),
        "predicted_rul_cycles": rul,
        "status": status_for(rul, CFG["fleet"]["critical_rul"], CFG["fleet"]["warning_rul"]),
        "model": STATE["predictor"].model_name,
    }


@app.post("/fleet")
def fleet(req: FleetRequest):
    preds = _predict(req.engines)
    ranked = rank_fleet(preds, CFG["fleet"]["critical_rul"], CFG["fleet"]["warning_rul"])
    cols = ["priority", "engine_id", "last_cycle", "predicted_rul", "status", "action"]
    return {"summary": readiness_summary(ranked), "ranking": ranked[cols].to_dict(orient="records")}
