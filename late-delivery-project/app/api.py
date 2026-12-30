import joblib, pandas as pd, shap
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime
from src.data import HUBS
from src.pipeline import RAW

art = joblib.load("models/model.joblib")
model, thr = art["model"], art["threshold"]
est = model[-1]
explainer = (shap.LinearExplainer(est, art["background"]) if hasattr(est, "coef_")
             else shap.TreeExplainer(est))
app = FastAPI(title="Late delivery early warning")

class Shipment(BaseModel):
    hub: Literal[tuple(HUBS)]
    vehicle_type: Literal["van", "truck", "bike"]
    distance_km: float = Field(gt=0, le=500)
    congestion: float = Field(ge=0, le=1)
    vehicle_age: float = Field(ge=0, le=40)
    weight_kg: float | None = Field(None, gt=0, le=5000)
    promised_minutes: float = Field(gt=0, le=2880)
    dwell_minutes: float = Field(ge=0, le=2880)
    dispatch_time: datetime   # IST

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(s: Shipment):
    row = s.model_dump()
    row["dispatch_time"] = s.dispatch_time.replace(tzinfo=None)
    X = pd.DataFrame([row])[RAW].astype({"weight_kg": float})
    p = float(model.predict_proba(X)[0, 1])
    v = explainer.shap_values(model[:-1].transform(X))
    v = v[1] if isinstance(v, list) else v
    v = v[0, :, 1] if v.ndim == 3 else v[0]
    top = sorted(zip(art["names"], v), key=lambda x: -abs(x[1]))[:3]
    return {"late_probability": round(p, 3), "warning": p >= thr, "threshold": thr,
            "top_factors": [{"feature": f, "impact": round(float(i), 3)} for f, i in top]}
