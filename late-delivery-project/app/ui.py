import os, datetime as dt, httpx, streamlit as st
from src.data import HUBS

API = os.getenv("API_URL", "http://localhost:8000")
st.title("Will this shipment be late?")
a, b = st.columns(2)
body = {"hub": a.selectbox("Hub", HUBS), "vehicle_type": b.selectbox("Vehicle", ["van","truck","bike"]),
        "distance_km": a.number_input("Route distance (km)", 1.0, 500.0, 30.0),
        "congestion": b.slider("Route congestion", 0.0, 1.0, 0.5),
        "vehicle_age": a.number_input("Vehicle age (years)", 0.0, 40.0, 4.0),
        "weight_kg": b.number_input("Weight (kg)", 1.0, 5000.0, 80.0),
        "promised_minutes": a.number_input("Promised time (minutes)", 1.0, 2880.0, 111.0),
        "dwell_minutes": b.number_input("Time at warehouse (minutes)", 0.0, 2880.0, 50.0)}
day = a.date_input("Dispatch date", dt.date.today())
tm = b.time_input("Dispatch time (IST)", dt.time(9, 0))
body["dispatch_time"] = dt.datetime.combine(day, tm).isoformat()
if st.button("Check risk"):
    try:
        r = httpx.post(f"{API}/predict", json=body, timeout=10)
        r.raise_for_status()
        out = r.json()
    except httpx.HTTPError as e:
        st.error(f"Could not reach the prediction service: {e}")
    else:
        (st.warning if out["warning"] else st.success)(
            f"{'Act now' if out['warning'] else 'Looks fine'}: {out['late_probability']:.0%} chance of delay")
        st.write("Main reasons (positive pushes towards late):")
        st.table(out["top_factors"])
