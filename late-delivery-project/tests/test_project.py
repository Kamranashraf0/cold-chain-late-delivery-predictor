import time, pandas as pd
from fastapi.testclient import TestClient
from app.api import app
from src.data import generate, build_table
from src.drift import reference, check

client = TestClient(app)
OK = dict(hub="Okhla", vehicle_type="van", distance_km=30, congestion=.5, vehicle_age=4,
          weight_kg=None, promised_minutes=111, dwell_minutes=50, dispatch_time="2026-08-10T09:00:00")

def test_cleaning():
    df = build_table(*generate(2000))
    assert len(df) == 2000 and df.hub.nunique() == 12
    assert (df.dwell_minutes >= 0).all() and df.dispatch_time.is_monotonic_increasing
    on_time_utc = df[(df.delivered_tz == "UTC") & (df.late == 1)]
    assert len(on_time_utc) > 0

def test_drift():
    df = build_table(*generate(3000))
    ref = reference(df)
    assert max(check(df, ref).values()) < .01
    assert check(df.assign(dwell_minutes=df.dwell_minutes*3), ref)["dwell_minutes"] > .2

def test_predict_and_latency():
    client.post("/predict", json=OK)
    start = time.perf_counter()
    r = client.post("/predict", json=OK)
    assert time.perf_counter() - start < .3
    assert r.status_code == 200 and 0 <= r.json()["late_probability"] <= 1

def test_validation():
    assert client.post("/predict", json={**OK, "congestion": 5}).status_code == 422
    assert client.post("/predict", json={**OK, "hub": "Pune"}).status_code == 422
