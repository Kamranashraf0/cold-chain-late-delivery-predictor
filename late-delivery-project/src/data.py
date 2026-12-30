"""Synthetic shipment data (the distributor is fictional) and cleaning."""
import numpy as np, pandas as pd

HUBS = ["Okhla","Narela","Bawana","Dwarka","Patparganj","Kirti Nagar","Mundka","Badli",
        "Rohini","Saket","Mayur Vihar","Najafgarh"]
RENAMED = {"Okhla Old": "Okhla", "NRL-Depot": "Narela", "Bawana Ind": "Bawana"}
UTC_HUBS = ["Dwarka", "Rohini", "Saket"]  # these scanners log UTC, the rest log IST

def generate(n=250_000, seed=42):
    r = np.random.default_rng(seed)
    routes = pd.DataFrame({"route_id": range(60), "distance_km": r.uniform(5, 90, 60).round(1),
                           "congestion": r.uniform(0, 1, 60).round(2)})
    vehicles = pd.DataFrame({"vehicle_id": range(300),
                             "vehicle_type": r.choice(["van", "truck", "bike"], 300, p=[.5, .35, .15]),
                             "vehicle_age": r.integers(0, 12, 300).astype(float)})
    start = pd.Timestamp("2025-01-01")
    disp = start + pd.to_timedelta(np.sort(r.uniform(0, 600 * 86400, n)).astype(int), unit="s")
    hub = r.integers(0, 12, n)
    rid, vid = r.integers(0, 60, n), r.integers(0, 300, n)
    weight = r.gamma(2, 40, n).round(1)
    dwell = r.gamma(2, 25, n) * np.where(r.random(n) < .12, 3, 1)
    d, c = routes.distance_km.values[rid], routes.congestion.values[rid]
    age = vehicles.vehicle_age.values[vid]
    promised_min = d * 2.2 + 45
    peak = np.isin(disp.hour, [8, 9, 10, 17, 18, 19])
    monsoon = np.isin(disp.month, [7, 8, 9])
    z = (-6.7 + .028*dwell + 2.0*c + 1.6*c*peak + .9*monsoon + .11*age + .012*d
         + .003*weight + (hub % 4 == 1)*.7 + r.normal(0, .5, n))
    late = r.random(n) < 1 / (1 + np.exp(-z))
    actual = promised_min + np.where(late, r.exponential(40, n) + 1, -r.uniform(0, 30, n))
    name = np.array(HUBS)[hub]
    logged = name.copy()
    for old, new in RENAMED.items():
        logged[(name == new) & (disp < start + pd.Timedelta(days=250))] = old
    delivered = disp + pd.to_timedelta(actual, unit="m")
    utc = np.isin(name, UTC_HUBS)
    delivered = delivered.where(~utc, delivered - pd.Timedelta("5h30min"))
    sh = pd.DataFrame({"shipment_id": np.arange(n), "hub": logged, "route_id": rid, "vehicle_id": vid,
        "weight_kg": np.where(r.random(n) < .04, np.nan, weight), "dispatch_time": disp,
        "promised_minutes": promised_min.round(), "delivered_time": delivered.round("s"),
        "delivered_tz": np.where(utc, "UTC", "IST")})
    # 5 scans per shipment; the file order is shuffled to mimic out-of-order uploads
    offsets = [("received", -dwell), ("sorted", -dwell*.6), ("loaded", -dwell*.2),
               ("temp_check", -dwell*.1), ("dispatched", np.zeros(n))]
    scans = pd.concat([pd.DataFrame({"shipment_id": sh.shipment_id, "event": e,
        "event_time": disp + pd.to_timedelta(m, unit="m")}) for e, m in offsets], ignore_index=True)
    scans = scans.sample(frac=1, random_state=seed, ignore_index=True)
    return sh, routes, vehicles, scans

def build_table(sh, routes, vehicles, scans):
    sh = sh.copy()
    sh["hub"] = sh.hub.replace(RENAMED)
    delivered = sh.delivered_time.where(sh.delivered_tz != "UTC", sh.delivered_time + pd.Timedelta("5h30min"))
    sh["late"] = ((delivered - sh.dispatch_time).dt.total_seconds()/60 > sh.promised_minutes + .02).astype(int)
    # only scans up to dispatch are used, so nothing from the future leaks in
    t = scans[scans.event.isin(["received", "dispatched"])].pivot_table(
        index="shipment_id", columns="event", values="event_time", aggfunc="min")
    dwell = ((t.dispatched - t.received).dt.total_seconds()/60).rename("dwell_minutes")
    df = sh.join(dwell, on="shipment_id").merge(routes, on="route_id").merge(vehicles, on="vehicle_id")
    return df.sort_values("dispatch_time", ignore_index=True)
