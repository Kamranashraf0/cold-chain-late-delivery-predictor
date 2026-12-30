import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW = ["hub","vehicle_type","distance_km","congestion","vehicle_age","weight_kg",
       "promised_minutes","dwell_minutes","dispatch_time"]
CAT = ["hub", "vehicle_type"]
NUM = ["distance_km","congestion","vehicle_age","weight_kg","promised_minutes","dwell_minutes",
       "hour","month","peak","monsoon","congestion_peak"]

def engineer(X):
    X = X.copy()
    t = pd.to_datetime(X["dispatch_time"])
    X["hour"], X["month"] = t.dt.hour, t.dt.month
    X["peak"] = t.dt.hour.isin([8,9,10,17,18,19]).astype(int)
    X["monsoon"] = t.dt.month.isin([7,8,9]).astype(int)
    X["congestion_peak"] = X["congestion"] * X["peak"]
    return X

def build(model):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CAT)])
    return Pipeline([("features", FunctionTransformer(engineer)), ("pre", pre), ("model", model)])
