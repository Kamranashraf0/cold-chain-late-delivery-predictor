import logging, sys, numpy as np, pandas as pd
KEYS = ["dwell_minutes","congestion","distance_km","weight_kg","vehicle_age"]
log = logging.getLogger("drift")

def reference(df):
    out = {}
    for c in KEYS:
        edges = np.unique(df[c].dropna().quantile(np.linspace(0,1,11)).to_numpy())[1:-1]
        share = np.bincount(np.searchsorted(edges, df[c].dropna()), minlength=len(edges)+1)
        out[c] = {"edges": edges.tolist(), "share": (share/share.sum()).tolist()}
    return out

def check(new, ref, limit=0.2):
    """Population Stability Index per feature; warns above the limit."""
    scores = {}
    for c, r in ref.items():
        n = np.bincount(np.searchsorted(r["edges"], new[c].dropna()), minlength=len(r["share"]))
        a, e = np.clip(n/n.sum(), 1e-4, None), np.clip(r["share"], 1e-4, None)
        scores[c] = float(((a-e)*np.log(a/e)).sum())
        if scores[c] > limit:
            log.warning("Drift in %s: PSI=%.2f", c, scores[c])
    return scores

if __name__ == "__main__":   # python -m src.drift new_data.csv
    import joblib
    logging.basicConfig()
    print(check(pd.read_csv(sys.argv[1]), joblib.load("models/model.joblib")["reference"]))
